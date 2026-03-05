import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")
import seaborn as sns
from nltk import word_tokenize
import os

import pandas as pd
import numpy as np
# from hipassbert.data_handler import VaultDataLoader
# from beir.datasets.data_loader import GenericDataLoader

from tqdm import tqdm

import logging
logger = logging.getLogger(__name__)


palette_name = "muted"
sns.color_palette(palette_name)
global_palette = sns.color_palette(palette_name)


FIG_PATH = os.path.join(os.getenv("STORAGE_DIR"), "figures")

length_df_path = FIG_PATH + "/dataset_lengths.csv"

def plot_length_density(df, datasets, xlim, filename, palette, title):
    plt.figure(figsize=(8, 5))

    ax = sns.kdeplot(
        data=df[df["dataset"].isin(datasets)],
        x="nb_words",
        hue="dataset",
        palette=palette,
        clip=xlim,
        common_norm=False,
        linewidth=1.2
    )

    for line in ax.get_lines():
        x_data = line.get_xdata()
        y_data = line.get_ydata()
        if x_data.min() <= 512 <= x_data.max():
            y_at_512 = np.interp(512, x_data, y_data)
            break
    else:
        y_at_512 = 0

    plt.vlines(512, 0, y_at_512 * 0.97, linestyle="--", linewidth=1, color=global_palette[7])
    ax.text(
        512,
        -0.02,
        "512",
        ha="left",
        va="top",
        fontsize=9,
        transform=ax.get_xaxis_transform(),  # x in data coords, y in axis coords
        color=global_palette[7]
    )

    plt.xlim(xlim)
    plt.xlabel("Nombre de mots")
    plt.ylabel("")
    sns.despine(left=True)
    plt.grid(axis="y", alpha=0.1)
    plt.title(title)

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


if os.path.exists(length_df_path):
    lengths_df = pd.read_csv(length_df_path)
else:
    vault_datasets = ["nq", "hotpotqa", "msmarco", "govreport", "summscreen", "qmsum"]

    palette_name = "muted"
    sns.color_palette(palette_name)
    palette = sns.color_palette(palette_name)
    palette

    all_lengths = []
    for dataset in tqdm(vault_datasets):
        corpus, queries, qrels = VaultDataLoader(dataset).load("test")

        if isinstance(corpus, dict):
            ids = corpus.keys()
        else:
            ids = corpus.ids

        lengths = []

        for docid in tqdm(ids):
            doc = corpus[docid]
            title = doc.get("title", "")
            text = doc.get("text", "")
            full_text = f"{title} {text}".strip()

            if not full_text:
                continue

            nb_words = len(word_tokenize(full_text))
            lengths.append(nb_words)

            all_lengths.append({
                "nb_words": nb_words,
                "dataset": dataset
            })

        dataset_lengths_df = pd.DataFrame(lengths, columns=["nb_words"])
        dataset_lengths_df.to_csv(f"{FIG_PATH}/{dataset}_lengths.csv", index=False)

    lengths_df = pd.DataFrame(all_lengths)
    lengths_df.to_csv(length_df_path, index=False)



group_1 = ["msmarco", "hotpotqa", "nq"]
group_2 = ["govreport", "summscreen", "qmsum"]

palette_group_1 = {
    ds: global_palette[i]
    for i, ds in enumerate(group_1)
}

palette_group_2 = {
    ds: global_palette[i + 3]   # shift colors forward
    for i, ds in enumerate(group_2)
}


plot_length_density(
    lengths_df,
    group_1,
    xlim=(-1000, 5000),
    filename=f"{FIG_PATH}/length_density_p2d.png", 
    palette=palette_group_1,
    title="Densité de longueur des documents des datasets de passage à document"
)

plot_length_density(
    lengths_df,
    group_2,
    xlim=(-100, 30000),
    filename=f"{FIG_PATH}/length_density_summ.png", 
    palette=palette_group_2,
    title="Densité de longueur des documents des datasets de production de résumé"
)
