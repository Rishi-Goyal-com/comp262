# -*- coding: utf-8 -*-
"""
COMP 262 - NLP and Recommender Systems
Project Phase 2, steps 16-17: local Hugging Face language models
Team 2

 Step 16  Ten reviews longer than 100 words, each summarised to about 50 words.
          Two models are compared:
            * facebook/bart-large-cnn      - a dedicated summariser (encoder-decoder,
                                             fine-tuned on CNN/DailyMail news)
            * Qwen/Qwen2.5-1.5B-Instruct   - a small instruction-tuned chat LLM that
                                             follows a prompt (length, style, focus)
 Step 17  One review that asks a question gets an automatic reply written as a
          customer service representative (Qwen2.5-1.5B-Instruct).

Both models are downloaded once from the Hugging Face Hub and then run fully
locally on the CPU (no API calls). First run downloads about 4.7 GB.

How to run
----------
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers accelerate sentencepiece pandas
    python team2_phase2_llm.py
    python team2_phase2_llm.py --reply-only     (step 17 only)
"""

import json
import os
import re
import sys
import time

import pandas as pd
import torch
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer,
                          set_seed)

from phase2_common import DUP_KEY, RANDOM_SEED, RES_DIR, RunLog, base_clean, load_full_reviews

# --reply-only re-runs step 17 alone (about 3 minutes) and keeps the step 16 results
REPLY_ONLY = "--reply-only" in sys.argv
log = RunLog("run_log_llm_reply.txt" if REPLY_ONLY else "run_log_llm.txt")
set_seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

SUMMARISER = "facebook/bart-large-cnn"
CHAT_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_WORDS = (40, 60)          # "about 50 words"


def n_words(text):
    return len(text.split())


# ============================================================================
# Data: unique reviews from the full file
# ============================================================================
log.section("DATA")
raw = load_full_reviews(log)
reviews = raw.drop_duplicates(subset=DUP_KEY).copy()
reviews["body"] = reviews["reviewText"].apply(base_clean)
reviews["n_words"] = reviews["body"].apply(n_words)

# 16. ten random reviews with more than 100 words. We pick 2 per star rating so
# the summaries cover happy, mixed and unhappy reviews, not only 5-star ones.
long_reviews = reviews[(reviews["n_words"] > 100) & (reviews["n_words"] <= 400)]
picked = (pd.concat([g.sample(2, random_state=RANDOM_SEED) for _, g in long_reviews.groupby("overall")])
          .sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True))
log(f"Reviews with 101-400 words: {len(long_reviews):,}; picked 10 (2 per star rating)")
log("Picked lengths: " + str(picked["n_words"].tolist()))

# 17. a review that asks a question: at least two question sentences that
# start like a real question (who / what / how / does / is / can / will ...)
QUESTION = re.compile(r"(?:^|[.!?]\s+)(?:who|what|why|how|when|where|which|does|do|is|are|can|could|"
                      r"will|would|should|has|have|did|anyone)\b[^.!?]{5,}\?", re.I)
reviews["n_questions"] = reviews["body"].apply(lambda t: len(QUESTION.findall(t)))
question_pool = reviews[(reviews["n_questions"] >= 2) & reviews["n_words"].between(40, 160)]
log(f"Reviews with 2+ genuine question sentences (40-160 words): {len(question_pool):,}")
question_review = question_pool.sample(1, random_state=RANDOM_SEED).iloc[0]


# ============================================================================
# STEP 16 - SUMMARISATION
# ============================================================================
log.section("STEP 16 - SUMMARISING 10 LONG REVIEWS TO ABOUT 50 WORDS")

# --- Model A: BART-large-CNN ------------------------------------------------
# Hyper-parameters: 4-beam search (more fluent than greedy, deterministic),
# min / max length in TOKENS set to 60-85 (about 45-60 English words),
# no_repeat_ngram_size=3 stops repeated phrases, length_penalty=1.0 neutral.
if not REPLY_ONLY:
    t0 = time.time()
    bart_tok = AutoTokenizer.from_pretrained(SUMMARISER)
    bart = AutoModelForSeq2SeqLM.from_pretrained(SUMMARISER).eval()
    log(f"Loaded {SUMMARISER} in {time.time() - t0:.0f}s")


def summarise_bart(text):
    enc = bart_tok(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        out = bart.generate(**enc, num_beams=4, min_length=60, max_length=85,
                            no_repeat_ngram_size=3, length_penalty=1.0, early_stopping=True)
    return bart_tok.decode(out[0], skip_special_tokens=True).strip()


# --- Model B: Qwen2.5-1.5B-Instruct ----------------------------------------
t0 = time.time()
qwen_tok = AutoTokenizer.from_pretrained(CHAT_LLM)
qwen = AutoModelForCausalLM.from_pretrained(CHAT_LLM, dtype=torch.float32).eval()
log(f"Loaded {CHAT_LLM} in {time.time() - t0:.0f}s")


def chat(messages, max_new_tokens, sample=False, temperature=0.7):
    """Run one chat turn through Qwen with its own chat template."""
    ids = qwen_tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                       return_dict=True)
    gen = dict(max_new_tokens=max_new_tokens, repetition_penalty=1.05)
    if sample:
        gen.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen.update(do_sample=False)
    with torch.no_grad():
        out = qwen.generate(**ids, **gen)
    return qwen_tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# Prompt engineering choices:
#  * a system role that fixes the task and the audience
#  * an explicit length target with a range, plus "one paragraph, no lists"
#  * what to keep (verdict, reasons, problems) and a guard against invented facts
#  * the review is fenced with triple quotes so it is clearly data, not instructions
#  * the star rating is given as context, so the summary's tone matches it
#  * greedy decoding: summaries should be faithful and reproducible, not creative
#  * one self-correction turn if the first answer misses the 40-60 word range
SUMMARY_SYSTEM = ("You summarise Amazon beauty product reviews for other shoppers. "
                  "You are accurate and concise and never add information that is not in the review.")
SUMMARY_PROMPT = ('Summarise the customer review below in about 50 words (between 40 and 60 words). '
                  'Keep the reviewer\'s overall verdict, the main reasons for it, and any problems they mention. '
                  'Write one paragraph in the third person ("The reviewer ..."), with no bullet points and no title.\n\n'
                  'Star rating: {stars} out of 5\nReview:\n"""\n{text}\n"""')


def summarise_qwen(text, stars):
    messages = [{"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_PROMPT.format(stars=stars, text=text)}]
    summary = chat(messages, max_new_tokens=110)
    retried = False
    if not TARGET_WORDS[0] <= n_words(summary) <= TARGET_WORDS[1]:
        retried = True
        messages += [{"role": "assistant", "content": summary},
                     {"role": "user", "content": f"That summary has {n_words(summary)} words. "
                                                 "Rewrite it in 45 to 55 words, same content."}]
        summary = chat(messages, max_new_tokens=110)
    return summary, retried


if not REPLY_ONLY:
    rows = []
    for k, r in picked.iterrows():
        t0 = time.time()
        s_bart = summarise_bart(r["body"])
        t_bart = time.time() - t0
        t0 = time.time()
        s_qwen, retried = summarise_qwen(r["body"], r["overall"])
        t_qwen = time.time() - t0
        rows.append({"id": k + 1, "stars": r["overall"], "review_words": r["n_words"],
                     "bart_words": n_words(s_bart), "qwen_words": n_words(s_qwen), "qwen_retried": retried,
                     "bart_seconds": round(t_bart, 1), "qwen_seconds": round(t_qwen, 1),
                     "review": r["body"], "bart_summary": s_bart, "qwen_summary": s_qwen})
        log(f"Review {k + 1}: {r['overall']} stars, {r['n_words']} words -> BART {n_words(s_bart)} words "
            f"({t_bart:.0f}s), Qwen {n_words(s_qwen)} words ({t_qwen:.0f}s){' after 1 retry' if retried else ''}")

    summ = pd.DataFrame(rows)
    log.table(summ, "22_llm_summaries.csv")
    in_range = lambda col: summ[col].between(*TARGET_WORDS).sum()
    log(f"\nWithin 40-60 words: BART {in_range('bart_words')}/10, Qwen {in_range('qwen_words')}/10")
    log(f"Average words: BART {summ['bart_words'].mean():.1f}, Qwen {summ['qwen_words'].mean():.1f}; "
        f"average review {summ['review_words'].mean():.0f} words")
    log(f"Average seconds per summary on CPU: BART {summ['bart_seconds'].mean():.1f}, Qwen {summ['qwen_seconds'].mean():.1f}")
    for _, r in summ.head(2).iterrows():
        log(f"\n--- Review {r['id']} ({r['stars']} stars, {r['review_words']} words) ---\n{r['review']}")
        log(f"\nBART ({r['bart_words']} words): {r['bart_summary']}")
        log(f"\nQwen ({r['qwen_words']} words): {r['qwen_summary']}")


# ============================================================================
# STEP 17 - CUSTOMER SERVICE REPLY TO A QUESTION
# ============================================================================
log.section("STEP 17 - AUTOMATIC CUSTOMER SERVICE REPLY")

# Prompt engineering choices (final version, after two iterations):
#  * role + tone in the system message (friendly, professional, brand voice)
#  * explicit, numbered rules: thank, empathise, answer EACH question, one next
#    step, word range, sign-off
#  * GROUNDING: a "known facts" block that the reply may use, and nothing else.
#    Version 1 (rules only, temperature 0.7) contradicted itself ("one bottle at
#    $9.65 ... includes both bottles"); version 2 (stricter rules) still made up
#    reasons ("bulk discounts"). A small model needs the facts handed to it, as a
#    real support agent would get them from the product listing.
#    Version 1 is kept in results/23a_llm_reply_v1_ungrounded.json.
#  * the review is fenced as data
#  * low temperature (0.3, top_p 0.9, fixed seed): natural wording but close to
#    the facts; greedy decoding was tested and garbled the unit-price fact
#  * one self-correction turn if the reply is longer than the limit
REPLY_SYSTEM = ("You are a friendly, professional customer service representative for an online beauty store. "
                "You reply publicly to customer reviews on the product page.")
REPLY_PROMPT = ("Write a reply to the customer review below.\n"
                "Rules:\n"
                "1. Thank the customer and mention what they liked.\n"
                "2. Acknowledge their concern with empathy and answer each question they ask.\n"
                "3. Use ONLY the known facts below. Do not invent reasons, policies, discounts or offers.\n"
                "4. Offer one clear next step.\n"
                "5. Between 60 and 100 words. Sign off as \"The Customer Care Team\".\n\n"
                "Known facts: {facts}\n\n"
                "Star rating: {stars} out of 5\nReview:\n\"\"\"\n{text}\n\"\"\"")
# Facts for the selected review (in production these come from the product listing).
# Both are stated in the review itself: Amazon told the customer $9.65 buys one bottle.
FACTS = ("The listed price of $9.65 is for one bottle, as Amazon confirmed to the customer. "
         "The '/count' figure is a unit price that Amazon shows automatically; it does not mean two bottles "
         "are included. The team will review how the price is displayed on the listing.")

set_seed(RANDOM_SEED)
t0 = time.time()
messages = [{"role": "system", "content": REPLY_SYSTEM},
            {"role": "user", "content": REPLY_PROMPT.format(facts=FACTS, stars=question_review["overall"],
                                                            text=question_review["body"])}]
first_reply = chat(messages, max_new_tokens=220, sample=True, temperature=0.3)
reply = first_reply
if n_words(reply) > 100:
    messages += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": f"That reply has {n_words(reply)} words. Rewrite it in 70 to 90 words. "
                                             "Keep the thanks, the empathy, the answer about the price, the next step and the sign-off."}]
    reply = chat(messages, max_new_tokens=220, sample=True, temperature=0.3)
log(f"Selected review ({question_review['overall']} stars, {question_review['n_words']} words, "
    f"{question_review['n_questions']} questions):\n{question_review['body']}")
if reply != first_reply:
    log(f"\nFirst draft ({n_words(first_reply)} words, over the limit):\n{first_reply}")
log(f"\nFinal reply ({n_words(reply)} words, {time.time() - t0:.0f}s):\n{reply}")
with open(os.path.join(RES_DIR, "23_llm_service_reply.json"), "w", encoding="utf-8") as f:
    json.dump({"model": CHAT_LLM, "decoding": "sampling, temperature 0.3, top_p 0.9, seed 42",
               "stars": int(question_review["overall"]), "review": question_review["body"],
               "first_draft": first_reply, "reply": reply, "known_facts": FACTS,
               "system_prompt": REPLY_SYSTEM, "user_prompt": REPLY_PROMPT}, f, indent=2)
log("  [json]   results/23_llm_service_reply.json")

log.save()
print("\nDone.")
