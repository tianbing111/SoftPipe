"""Build FlowBlock-SFT training dataset.

Produces a single ``postprocess_<split>.jsonl`` file under ``--out_dir``.

Each line is a sample dict::

    {"messages": [...], "flag": <bool>, "replay_mode": <"flowblock"|"oput">}

The ``replay_mode`` field tells the FlowBlock trainer which branch to take:

- ``oput``: standard DMax OPUT two-pass training (uses ``flag`` to control the
  on-policy substitution, exactly like ``build_dataset_oput.py``).
- ``flowblock``: train block ``B+1`` to use a soft / on-policy ``B`` upstream
  block under FlowBlock-shaped attention. ``flag`` is unused.

Mixing is controlled by ``--flowblock_copies`` and ``--oput_copies``. Each
source example contributes ``flowblock_copies`` flowblock entries plus
``2 * oput_copies`` OPUT entries (oput needs both ``flag=True`` and
``flag=False`` versions). Default ratio: 2 flowblock + 2 oput per source = 50/50.
"""

import argparse
import json
import os

from datasets import DatasetDict, concatenate_datasets, load_dataset


def _build_messages(example):
    return [
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]


def format_oput_true(example):
    return {"messages": _build_messages(example), "flag": True, "replay_mode": "oput"}


def format_oput_false(example):
    return {"messages": _build_messages(example), "flag": False, "replay_mode": "oput"}


def format_flowblock(example):
    return {"messages": _build_messages(example), "flag": False, "replay_mode": "flowblock"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset_path",
        type=str,
        default="Zigeng/DMax-LLaDA-2.0-Mini-Math-Trajectories",
        help="HF dataset name or local path passed to load_dataset(). For "
             "offline runs, point this at a local snapshot.",
    )
    p.add_argument("--out_dir", type=str, default="./my_data_flowblock")
    p.add_argument("--flowblock_copies", type=int, default=2,
                   help="Number of flowblock-mode entries per source example.")
    p.add_argument("--oput_copies", type=int, default=1,
                   help="Number of OPUT pairs per source example. Each pair = "
                        "one flag=True and one flag=False entry, so total OPUT "
                        "entries per source = 2 * oput_copies.")
    p.add_argument("--max_samples", type=int, default=None,
                   help="If set, take only the first N source examples per "
                        "split before duplication. Useful for smoke tests.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    raw = load_dataset(args.dataset_path)

    if args.max_samples is not None:
        raw = DatasetDict({
            split: ds.select(range(min(args.max_samples, len(ds))))
            for split, ds in raw.items()
        })

    drop_cols = ["question", "answer"]

    pieces_by_split = {split: [] for split in raw.keys()}

    for _ in range(args.flowblock_copies):
        flow = raw.map(format_flowblock, remove_columns=drop_cols)
        for split in raw.keys():
            pieces_by_split[split].append(flow[split])

    for _ in range(args.oput_copies):
        ot = raw.map(format_oput_true, remove_columns=drop_cols)
        of = raw.map(format_oput_false, remove_columns=drop_cols)
        for split in raw.keys():
            pieces_by_split[split].append(ot[split])
            pieces_by_split[split].append(of[split])

    merged = DatasetDict({
        split: concatenate_datasets(pieces).shuffle(seed=args.seed)
        for split, pieces in pieces_by_split.items()
    })

    os.makedirs(args.out_dir, exist_ok=True)

    for split, ds in merged.items():
        out_path = os.path.join(args.out_dir, f"postprocess_{split}.jsonl")
        n_flow = 0
        n_oput_t = 0
        n_oput_f = 0
        with open(out_path, "w", encoding="utf-8") as f:
            for r in ds:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if r["replay_mode"] == "flowblock":
                    n_flow += 1
                elif r["flag"]:
                    n_oput_t += 1
                else:
                    n_oput_f += 1
        total = n_flow + n_oput_t + n_oput_f
        print(
            f"[{split}] saved {out_path} | total={total} "
            f"flowblock={n_flow} ({n_flow/total:.1%}) "
            f"oput_true={n_oput_t} oput_false={n_oput_f}"
        )


if __name__ == "__main__":
    main()
