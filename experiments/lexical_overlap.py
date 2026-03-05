import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from hipassbert.data_handler import VaultDataLoader
from nltk import word_tokenize
from nltk.probability import FreqDist
import nltk
import pandas as pd
from tqdm import tqdm
from random import randint
import seaborn as sns
import json
import matplotlib.pyplot as plt

stopwords = set(nltk.corpus.stopwords.words('english'))

def detect_wikipedia(text):
    paragraphs = text.split("\n")

    summary = []
    for idx, par in enumerate(paragraphs):

        length = par.count(" ")+1
        
        if length>1:
            capitalized = par[0].isupper()
            dotted = par[-1]=="."

            if (length<10) & capitalized & dotted:
                break

            summary.append(par)

    if len(summary)>=6: # Safeguard in case the pattern is unable to identify the summary
        summary = summary[:6]
        idx=6

    final_summary = " ".join(summary)
    final_text = " ".join(paragraphs[idx:])

    return final_text, final_summary

def show_random_example(corpus, queries, qrels):
    from random import randint
    qrel_list = list(qrels.keys())

    random_idx = randint(0, len(qrel_list)-1)
    qid = qrel_list[random_idx]
    qrel = qrels[qid]
    query = queries[qrel_list[random_idx]]
    docid = list(qrel.keys())[0]
    doc = corpus[docid]

    lexical_overlap = evaluate_lexical_overlap(doc, query)

    print("Lexical Overlap Stats:")
    print(lexical_overlap)

    print("Query:")
    print(query)
    print("\nDocument:")
    print(doc["text"])
    print("\nQrel:")
    print(qrel)


def evaluate_lexical_overlap(doc, query):
    doc_tokens = word_tokenize(doc["text"].lower())
    query_tokens = word_tokenize(query.lower())
    doc_tokens = [t for t in doc_tokens if t.isalnum() and t not in stopwords]
    query_tokens = [t for t in query_tokens if t.isalnum() and t not in stopwords]

    doc_freq = FreqDist(doc_tokens)
    query_freq = FreqDist(query_tokens)

    common_tokens = set(doc_freq.keys()).intersection(set(query_freq.keys()))
    common_count = sum([min(doc_freq[t], query_freq[t]) for t in common_tokens])

    precision = common_count / len(query_tokens) if len(query_tokens) > 0 else 0.0
    recall = common_count / len(doc_tokens) if len(doc_tokens) > 0 else 0.0
    if (precision + recall) > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
    else:
        f1 = 0.0

    return {
        "common_token_count": common_count,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


palette_name = "muted"
palette = sns.color_palette(palette_name)

vault_datasets = ["nq", "hotpotqa", "msmarco", "govreport", "summscreen", "qmsum"]
bright_datasets = ["bright_aops", "bright_biology", "bright_earth_science", "bright_economics", "bright_leetcode", "bright_pony", "bright_psychology", "bright_robotics", "bright_stackoverflow", "bright_sustainable_living", "bright_theoremqa_questions", "bright_theoremqa_theorems" ]
datasets = vault_datasets + bright_datasets
overlap_results = {}

for dataset in datasets:
    print(f"Doing {dataset}...")
    dataset_overlap_results = pd.DataFrame()
    split = "test"
    corpus, queries, qrels = VaultDataLoader(f"{dataset}").load(split)
    qrel_list = list(qrels.keys())
    for example in tqdm(qrels):
        random_idx = randint(0, len(qrel_list)-1)
        qid = qrel_list[random_idx]
        qrel = qrels[qid]
        query = queries[qrel_list[random_idx]]
        docid = list(qrel.keys())[0]
        doc = corpus[docid]

        lexical_overlap = evaluate_lexical_overlap(doc, query)
        row = pd.Series(lexical_overlap)
        dataset_overlap_results = pd.concat([dataset_overlap_results, row.to_frame().T], ignore_index=True)
    overlap_results[dataset] = dataset_overlap_results

output_path ="/u/poellhul/Documents/Masters/VAULT/lexical_overlap.json"
with open(output_path, "w") as f:
    json.dump({k: v.to_dict(orient="list") for k, v in overlap_results.items()}, f)

# Load data
with open("/u/poellhul/Documents/Masters/VAULT/lexical_overlap.json", "r") as f:
    lexical_overlap = json.load(f)

# Define datasets
vault_datasets = ["nq", "hotpotqa", "msmarco", "govreport", "summscreen", "qmsum"]
bright_datasets = [k for k in lexical_overlap.keys() if (k.startswith('bright_') and not k.endswith(("aops", "questions", "theorems")))]

# Prepare data
vault_data = [lexical_overlap[ds]['precision'] for ds in vault_datasets]
bright_data = [lexical_overlap[ds]['precision'] for ds in bright_datasets]

# Labels
vault_labels = [ds.replace('-', ' ').title() for ds in vault_datasets]
bright_labels = [ds.replace('bright_', '').replace('_', ' ').title() for ds in bright_datasets]

# Create side-by-side figure with shared y-axis
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

# VAULT boxplots
bp1 = ax1.boxplot(vault_data, vert=True, patch_artist=True)
ax1.set_xticklabels(vault_labels, rotation=45, ha='right')
ax1.set_ylabel('Proportion of Query in Document')
ax1.set_title('VAULT')
for patch in bp1['boxes']:
    patch.set_facecolor(palette[0])
    patch.set_alpha(0.7)

# BRIGHT boxplots
bp2 = ax2.boxplot(bright_data, vert=True, patch_artist=True)
ax2.set_xticklabels(bright_labels, rotation=45, ha='right')
ax2.set_title('BRIGHT')
for patch in bp2['boxes']:
    patch.set_facecolor(palette[1])
    patch.set_alpha(0.7)

# plt.suptitle('Lexical Overlap: Proportion of Query in Document', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('lexical_overlap.png', dpi=150, bbox_inches='tight')
