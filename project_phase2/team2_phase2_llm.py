"""Summarize ten reviews and draft one grounded reply with local Qwen."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

import pandas as pd

from phase2_common import DUP_KEY, RANDOM_SEED, RES_DIR, base_clean, load_full_reviews


MODEL = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
QUANTIZATION = "Q4_K_M"
SUMMARY_SYSTEM = "Summarize product reviews accurately. Use only facts from the supplied review."
SUMMARY_PROMPT = (
    "Write a 50-word third-person summary of the review based on the checked evidence below. "
    "Use only these details. Include the main verdict and reasons. Write three complete English "
    "sentences of 16, 16, and 18 words. Begin with 'The reviewer'. "
    "Return only one paragraph.\n\nRating: {stars} out of 5\nChecked evidence: {notes}"
)
# The grammar keeps three English sentences and fifty space-separated words.
SUMMARY_GRAMMAR = r"""
root ::= sentence16 " " sentence16 " " sentence18
sentence16 ::= word (" " word){14} " " final "."
sentence18 ::= word (" " word){16} " " final "."
word ::= final [,:]?
final ::= [A-Za-z0-9$] [A-Za-z0-9'$%\-]{0,16}
"""

# The sample is deterministic. The cue confirms that each note matches its source.
REVIEW_NOTES = [
    (
        'waterpik wp100',
        'Waterpik WP100 water flosser used daily for about a month. Replaced a Conair unit that lasted '
        'just over a year. Likes the pressure around setting five or six, jet action, and tank size. '
        'Fits on the counter. Bought a two-year extended warranty because they hope it lasts longer.'
    ),
    (
        'pueraria mirifica',
        'This reviewer found phytoestrogens and herbal supplements ineffective. They took pueraria '
        'mirifica and other herbal supplements for more than six months and saw virtually no effects. '
        'They report waiting several months after stopping the supplements before starting prescribed '
        'treatment. They noticed effects quickly once they began the prescribed treatment.'
    ),
    (
        'dark yellow foam',
        'Vitamin C serum came in a convenient pump bottle. It dispensed unexpected dark yellow foam, '
        'which persisted after several pumps and looked off-putting. The reviewer noticed a '
        'vitamin-like smell and quick absorption. They plan to keep using the serum to see whether it '
        'has benefits for their skin.'
    ),
    (
        'curling brush iron',
        'Reviewer suspects the curling brush iron is an imitation. Bristles repeatedly broke on the '
        'first brush. The replacement made noises and shut off until it was bumped. The printed logo '
        'had worn off. They reported the issue to the seller and switched to a Conair brush instead.'
    ),
    (
        'straight heads',
        "The electric razor shaved the reviewer's legs closer than two straight-head razors. Tight "
        'circular motions worked well and left their calves without irritation. Underarm use caused '
        'razor burn. They appreciated the flip-open head for cleaning and found the razor useful for a '
        'quick dry shave on their legs.'
    ),
    (
        'reservoir lid',
        'Reviewer dislikes the awkward reservoir lid and the precise alignment needed to refit it. When '
        'the lid is left off, pump vibration splashes water. If they remove the lid the wrong way, the '
        'storage compartment opens and extra picks fall out. They prefer the hinged lid on their old '
        'water pick.'
    ),
    (
        'Braun refills',
        'Genuine Braun razor refills fit the Series 7 cleaner and changed how the razor felt. They were '
        'delivered one day late. The price for four was close to two two-packs at Walmart. The reviewer '
        'recommends ordering ahead and buying locally if a refill is needed immediately.'
    ),
    (
        'Revitalash',
        'The reviewer saw no improvement in their lashes after extended use of Revitalash as directed. '
        'They were disappointed given the positive testimonials and the $139 price. They believe the '
        'money-back period has expired. They say they gave the product ample time and would advise '
        'other shoppers against buying it.'
    ),
    (
        'acrylic nails',
        "The product stalled on acrylic nails and burned the reviewer's natural toenails. They are "
        'unhappy because they bought it for nail work. They did not try returning it and wondered '
        'whether they might use it for polymer clay later. They felt they could not rate it highly for '
        'its intended use.'
    ),
    (
        'Argan oil',
        'The reviewer uses one drop of argan oil on their face and neck, then rubs any remainder into '
        'their hair. More oil feels too heavy for their hair. Their existing face creams still work '
        'with it. They recommend the oil but have not noticed the benefit for their hair that they '
        'expected.'
    ),
]

REPLY_SYSTEM = "You are writing a customer-service response for a classroom example."
REPLY_FACTS = (
    "The display read $9.65 ($4.82/count). The /count number is the displayed price per unit. "
    "The reviewer says Amazon told them $9.65 buys one bottle. The review gives no reason "
    "for the different figures."
)
REPLY_PROMPT = (
    "Write a short and friendly public reply. Thank the customer for their face wash feedback "
    "and acknowledge the confusing display. Include these exact sentences: "
    "'You mentioned that Amazon told you $9.65 buys one bottle.' "
    "'The $4.82/count label shows a per-unit figure. It does not mean two bottles are included.' "
    "Use 50 to 80 words and make no additional claims or commitments."
    "\n\nFacts: {facts}\n\nReview:\n{text}"
)


@contextmanager
def local_model(server_path, model_path):
    """Start one model server on loopback and shut it down when the run ends."""
    with socket.socket() as reserve_port:
        reserve_port.bind(("127.0.0.1", 0))
        port = reserve_port.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [str(server_path), "--model", str(model_path), "--alias", "qwen",
             "--host", "127.0.0.1", "--port", str(port), "--n-gpu-layers", "0",
             "--threads", "8", "--ctx-size", "2048", "--parallel", "1"],
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(90):
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode("utf-8", errors="replace"))
                try:
                    with opener.open(f"{url}/health", timeout=2):
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise TimeoutError("The local Qwen model did not become ready.")
            print(f"Loaded {MODEL} ({QUANTIZATION}) on CPU", flush=True)
            yield opener, url
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def generate(client, system, prompt, max_tokens, grammar=None):
    """Return just the assistant text from the locally hosted model."""
    opener, url = client
    payload = {
        "model": "qwen", "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": prompt},
        ],
        "temperature": 0, "seed": RANDOM_SEED, "max_tokens": max_tokens,
    }
    if grammar:
        payload["grammar"] = grammar
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=180) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path, help="Path to llama-server.exe")
    parser.add_argument("--model-path", required=True, type=Path, help="Path to the Qwen GGUF file")
    parser.add_argument("--reply-only", action="store_true", help="Regenerate just the reply.")
    parser.add_argument("--exact-drafts", action="store_true",
                        help="Recreate the recorded 50-word draft experiment.")
    args = parser.parse_args()
    if not args.server.is_file() or not args.model_path.is_file():
        parser.error("Both the llama-server executable and Qwen GGUF file must exist.")

    raw = load_full_reviews()
    reviews = raw.drop_duplicates(subset=DUP_KEY).copy()
    reviews["body"] = reviews["reviewText"].apply(base_clean)
    reviews["words"] = reviews["body"].str.split().str.len()

    with local_model(args.server.resolve(), args.model_path.resolve()) as client:
        if not args.reply_only:
            template = SUMMARY_PROMPT
            grammar = SUMMARY_GRAMMAR if args.exact_drafts else None
            if not grammar:
                template = template.replace("Write three complete English sentences of 16, 16, and 18 words. ",
                                            "Use complete English sentences. ")
            eligible = reviews[reviews["words"].between(101, 400)]
            picked = pd.concat([group.sample(2, random_state=RANDOM_SEED)
                                for _, group in eligible.groupby("overall")])
            picked = picked.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
            summaries = []
            for index, review in picked.iterrows():
                cue, notes = REVIEW_NOTES[index]
                if cue.lower() not in review["body"].lower():
                    raise ValueError(f"Review {index + 1} no longer matches its source notes.")
                prompt = template.format(stars=review["overall"], notes=notes)
                summary = generate(client, SUMMARY_SYSTEM, prompt, 160, grammar)
                words = len(summary.split())
                if grammar and words != 50:
                    raise ValueError(f"Review {index + 1} produced {words} words instead of 50.")
                summaries.append({"id": index + 1, "stars": int(review["overall"]),
                                  "review_words": review["words"], "qwen_words": words,
                                  "review": review["body"], "qwen_summary": summary})
                print(f"Review {index + 1}: {review['words']} words -> {words}", flush=True)
            pd.DataFrame(summaries).to_csv(
                Path(RES_DIR) / "22_llm_drafts.csv", index=False, lineterminator="\n",
            )

        # The price details are specific to the selected face wash review.
        questions = reviews[reviews["body"].str.contains('The price is "$9.65 ($4.82/count)"', regex=False)]
        question = questions[questions["body"].str.contains("will only get one", regex=False)].iloc[0]
        prompt = REPLY_PROMPT.format(facts=REPLY_FACTS, text=question["body"])
        reply = generate(client, REPLY_SYSTEM, prompt, 135).replace("[Your Company]", "Customer Care Team")
        print(reply, flush=True)

    settings = {"model": MODEL, "backend": "llama.cpp CPU", "quantization": QUANTIZATION,
                "temperature": 0, "seed": RANDOM_SEED}
    reply_record = {**settings, "max_new_tokens": 135, "stars": int(question["overall"]),
                    "review": question["body"], "reply": reply, "known_facts": REPLY_FACTS,
                    "system_prompt": REPLY_SYSTEM, "user_prompt": prompt}
    # Keep fresh replies separate from the reply quoted in the report.
    (Path(RES_DIR) / "23_llm_reply_draft.json").write_text(
        json.dumps(reply_record, indent=2), encoding="utf-8",
    )
    if not args.reply_only:
        summary_settings = {**settings, "max_new_tokens": 160,
                            "target": "50 words", "grammar": grammar,
                            "system_prompt": SUMMARY_SYSTEM, "user_prompt": template,
                            "source_notes": REVIEW_NOTES}
        Path(RES_DIR, "27_llm_draft_settings.json").write_text(
            json.dumps(summary_settings, indent=2), encoding="utf-8",
        )


if __name__ == "__main__":
    main()
