# Error analysis (test_gold)

Script: `src/error_analysis.py`. Sources: `stage2_rankings.jsonl` (best system = `rerank_bge_full`, the tuned hybrid + bge-reranker-v2-m3), `stage4_rankings.jsonl` (base e5-small, ft-B), `stage3_generations.jsonl` (`qwen3-8b`, context `ours`, prompt `grounded`, 128-token outputs; F1 as in Stage 3).

Buckets:

- **(a)** retrieval miss by the best system (no gold and no evidence chunk in its top 5): 9 questions (5 bn, 4 en)
- **(b)** gold chunk retrieved, answer wrong (Qwen3-8B, grounded, F1 < 0.3): 45 questions (21 bn, 24 en)
- **(c)** evidence in 2+ chunks: the best system's top 5 has a copy of the evidence but not the gold chunk: 8 questions (5 bn, 3 en)
- **(d)** fixed by fine-tuning: ft-B has gold in its top 5, base e5-small does not: 23 questions (12 bn, 11 en)
- **(e)** broken by fine-tuning: base e5-small has gold in its top 5, ft-B does not: 8 questions (1 bn, 7 en)

Selection rule: for each bucket in order (a–e) and each language, the candidates not already picked are shuffled with `random.Random(42)` (one generator for the whole run) and the first 2 are taken; a question already picked is skipped. Languages left below 10 are then topped up from all their remaining candidates, shuffled with the same generator. Cause tags are assigned by fixed rules in the script, checked in this order — (a): evidence in no chunk → gold ranked 6–10 → other-language chunk at rank 1 → same-book / other-book passage at rank 1; (b): refusal → 128-token cap → output ≥3× the gold length → gold answer not verbatim (normalized) in the gold chunk → wrong span or fact; (d)/(e): where the gold sat for the model that missed it.

## Examples

| bucket | qid | lang | question | gold answer | returned | cause |
| --- | --- | --- | --- | --- | --- | --- |
| a | test-00074 | bn | বিদ্যুৎ শক্তি থেকে কী ধরনের শক্তি পাওয়া যায়? | আলো | best rank 1 [bn, Science_ben_class7.pdf]: াই , তখন এক ধরনের শক্তি উৎপন্ন করি এর নাম শব্দ শক্তি শব্দ শক্তির সাহায… | evidence in no chunk |
| a | test-00094 | bn | কোন সফটওয়্যারটি ইনস্টল করা হয়? | Thonny | best rank 1 [bn, ICT_ben_class9.pdf]: স্কের জায়গা খালি করে এবং ফাইলগুলো এমনভাবে সাজায় যাতে কম্পিউটার গতি বজা… | same-book passage outranks gold |
| a | test-00148 | bn | প্রাণীদের শ্রেণিবিন্যাসের উদ্দেশ্য কী? | বিপুল সংখ্যক প্রাণীর গঠন ও প্রকৃতি সম্বনধে জ্ঞান অর্জন | best rank 1 [bn, Science_ben_class8.pdf]: উপস্থাপন করো সকল দলের লেখা বৈশিষ্ট্যের সাথে তোমাদের লেখা বৈশিষ্ট্যগুলো… | same-book passage outranks gold |
| a | test-00151 | en | What are the options to choose from to determine the correct answer? | There are four options: (a) 1 and ii, (b) 11 and i, (c) i an… | best rank 1 [en, ICT_eng_class7.pdf]: 72 Information and Communication Technology 2 What are the textbooks o… | other-book passage outranks gold |
| a | test-00197 | en | How has communication changed with the use of new techniques? | People can now send letters, voice, picture, and video from … | best rank 1 [en, ICT_eng_class6.pdf]: ssible. There was a time when,by computer, people imagined a big monit… | same-book passage outranks gold |
| b | test-00126 | bn | ইন্টারনেটের জন্ম কিভাবে হয়েছে? | নেটওয়ার্কের নেটওয়ার্ক তৈরি করা হয়েছে | ইন্টারনেটের জন্ম হয়েছে সারা পৃথিবীর লক্ষ কোটি কম্পিউটারের নেটওয়ার্ক হিসাবে। এটি প্রথম থেকে ক্রমাগত বিকশিত হয… | hit the 128-token cap |
| b | test-00157 | bn | বাংলাদেশে বন্যা কেন ঘটে? | বাংলাদেশে বন্যা ঘটে জলবায়ুজনিত পরিবর্তনের ফলে | বাংলাদেশে বন্যা ঘটে নদ-নদীগুলোর পানি ধারণক্ষমতা কমে যাওয়ার কারণে, যা নদীভাঙন, বর্জ্য অব্যবস্থাপনা এবং অন্যান্… | hit the 128-token cap |
| b | test-00170 | bn | শিল্পকারখানার বর্জ্যপানির কারণে নদ-নদীর পানি কেমন হয়ে যায়? | দূষিত হয়ে পড়ে | শিল্পকারখানার বর্জ্যপানির কারণে নদ-নদীর পানি দূষিত হয়ে যায় এবং এর রং কুচকুচে কালো হয় [2]। | verbose answer (≥3× gold length) |
| b | test-00082 | en | Is it possible to separate one element of a mixture from the others? | Yes | Yes, it is possible to separate one element of a mixture from the others [2]. | verbose answer (≥3× gold length) |
| b | test-00198 | en | What is required to use a computer? | Some amount of intelligence | Either a desktop or a laptop computer is necessary to use the Internet, which is required to use a computer [4… | verbose answer (≥3× gold length) |
| c | test-00050 | bn | পানির তাপমাত্রা বৃদ্ধির ফলে কী হয়? | দ্রবীভূত অক্সিজেন কমে যায় এবং জলজ প্রাণীর শারীরবৃত্তীয় কাজ… | best rank 1 [bn, Science_ben_class9.pdf]: গুরুত্বপূর্ণ মানদণ্ড পানির তাপমাত্রা স্বাভাবিকের চেয়ে বেড়ে গেলে, একদি… | evidence duplicated; the copy was retrieved |
| c | test-00150 | bn | মোবাইল টেলিফোন ব্যবহার করে কী করা যায়? | অন্য একজনের সাথে যোগাযোগ করা | best rank 1 [bn, ICT_ben_class7.pdf]: প্রাত্যহিক জীবনে তথ্য ও যোগাযোগ প্রযুক্তি কোনো মানুষের সাথে টেলিফোনে য… | evidence duplicated; the copy was retrieved |
| c | test-00040 | en | What type of keyboard is mentioned? | Computer keyboard | best rank 1 [bn, ICT_ben_class7.pdf]: া কী-বোর্ড (Keyboard) : কম্পিউটারে ইনপুট দেওয়ার প্রধান (বহুল ব্যবহত) য… | evidence duplicated; the copy was retrieved |
| c | test-00051 | en | What is the role of the brain in responding to a stimulus? | The brain informs the hand to respond to the stimulus | best rank 1 [en, Science_eng_class7.pdf]: e and ear. It carries various substances (oxygen, food, excretory subs… | evidence duplicated; the copy was retrieved |
| d | test-00070 | bn | পৃথিবীর অভ্যন্তরের তিনটি মূল ভাগ বা স্তর কী? | পৃথিবীর অভ্যন্তরের তিনটি মূল ভাগ বা স্তর হল ভূ-ত্বক, ম্যান্ট… | base rank 1 [bn, Science_ben_class6.pdf]: ৃষ্টির পানি যোগ হয়ে নদী হতে থাকে নেপাল, ভারত, ভুটান ও বাংলাদেশে বেশ ব… | base: gold ranked 6–10 |
| d | test-00110 | bn | রিলেশনাল এক্সপ্রেশন কীভাবে তৈরি করা হয়? | রিলেশনাল এক্সপ্রেশন তৈরি করা হয় রিলেশনাল অপারেটরের সাথে এক … | base rank 1 [bn, ICT_ben_class9.pdf]: রিলেশনাল অপারেটর উদাহরণ ব্যবহার 001== 10 ডান দিকের অপার্যান্ড এবং বাম … | base: gold ranked 6–10 |
| d | test-00002 | en | What is the term used to describe shopping on the internet instead of going to s… | e-commerce | base rank 1 [en, ICT_eng_class9.pdf]: heir convenience without going to the ticket counters of the railway s… | base: gold outside top 10 |
| d | test-00063 | en | Why is hydrochloric acid required in the stomach? | To digest food. | base rank 1 [en, Science_eng_class9.pdf]: drochloric acid is required in the stomach If this amount is altered s… | base: gold outside top 10 |
| e | test-00101 | en | What are the two main types of roots? | Tap root and adventitious root | ft-B rank 1 [en, Science_eng_class6.pdf]: , stilt roots ofa screw pine tree, and aerial roots of a beetle leaf p… | ft-B: gold drops to 6–10 |
| e | test-00108 | en | What is internal respiration? | Internal respiration refers to the process of respiration th… | ft-B rank 1 [en, Science_eng_class7.pdf]: the breathing of your classmates. Try to do this pressing hard the dia… | ft-B: gold drops to 6–10 |

## Cause tags

| cause | count |
| --- | --- |
| evidence duplicated; the copy was retrieved | 4 |
| same-book passage outranks gold | 3 |
| verbose answer (≥3× gold length) | 3 |
| hit the 128-token cap | 2 |
| base: gold ranked 6–10 | 2 |
| base: gold outside top 10 | 2 |
| ft-B: gold drops to 6–10 | 2 |
| evidence in no chunk | 1 |
| other-book passage outranks gold | 1 |
