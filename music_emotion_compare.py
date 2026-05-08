"""
music_emotion_compare.py — Master script for running and comparing all 4 RL algorithms.
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import music_emotion_ql as ql
import music_emotion_sarsa as sarsa
import music_emotion_double_ql as dql
import music_emotion_double_sarsa as dsarsa

COLORS = {
    "Q-Learning": ("#3498db", "o"),
    "SARSA": ("#e67e22", "s"),
    "Double Q-Learning": ("#9b59b6", "^"),
    "Double SARSA": ("#2ecc71", "D")
}

def print_master_summary(results_dict: dict, label: str):
    print("\n" + "=" * 90)
    print(f"  MASTER COMPARISON TABLE  [{label}]")
    print("  {:30s} | {:^8s} | {:^8s} | {:^20s}".format(
        "Algorithm", "<30 deg", "<60 deg", "Mean err clip6"))
    print("-" * 90)

    for algo, res in results_dict.items():
        n = len(res)
        c20 = sum(1 for r in res if r["conv_30"])
        c60 = sum(1 for r in res if r["conv_60"])
        fe = [r["final_err"] for r in res]
        mean_fe = np.mean(fe)
        std_fe = np.std(fe)

        print("  {:30s} | {:4d}/{} | {:4d}/{} | {:5.1f} deg +- {:4.1f} deg".format(
            algo, c20, n, c60, n, mean_fe, std_fe))

    print("-" * 90)
    print("  {:30s} | {:>8s} | {:>8s} | {:5.1f} deg +- {:4.1f} deg".format(
        "Paper (Q-Learning)", "N/A", "N/A", 57.0, 2.8))
    print("=" * 90 + "\n")

def plot_comparison_angular_error(results_dict: dict, save_path: str, title: str):
    iters = np.arange(1, 7)
    fig, ax = plt.subplots(figsize=(8, 5))

    for algo, res in results_dict.items():
        color, marker = COLORS[algo]
        all_e = np.array([r["errors"] for r in res])
        mean_e = all_e.mean(axis=0)
        ax.plot(iters, mean_e, f"-{marker}", color=color, lw=2, ms=6, label=algo)

    ax.axhline(60, color="gray", ls="--", lw=1.2, label="60° threshold")
    ax.axhline(30, color="green", ls="--", lw=1.2, label="30° threshold")
    ax.set_xlabel("Music Clip # (Iteration)", fontsize=11)
    ax.set_ylabel("Angular Error (deg)", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(iters)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")

def plot_comparison_convergence_bar(results_dict: dict, save_path: str, title: str):
    algos = list(results_dict.keys())
    n = len(results_dict[algos[0]])

    c20_counts = [sum(1 for r in results_dict[a] if r["conv_30"]) for a in algos]
    c60_counts = [sum(1 for r in results_dict[a] if r["conv_60"]) for a in algos]

    x = np.arange(len(algos))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, c20_counts, width, label="< 30°", color="#3498db")
    bars2 = ax.bar(x + width/2, c60_counts, width, label="< 60°", color="#e67e22")

    for b, v in zip(bars1, c20_counts):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v}/{n}", ha="center", va="bottom", fontsize=9)
    for b, v in zip(bars2, c60_counts):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v}/{n}", ha="center", va="bottom", fontsize=9)

    ax.axhline(19, ls="--", color="red", lw=1.2, label="Paper (Q-Learning 19/32)")
    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=11)
    ax.set_ylim(0, n + 3)
    ax.set_ylabel("# Subjects converged", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")

def plot_final_error_boxplot(results_dict: dict, save_path: str, title: str):
    algos = list(results_dict.keys())
    data = [[r["final_err"] for r in results_dict[a]] for a in algos]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, tick_labels=algos, patch_artist=True, notch=False)

    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(COLORS[algos[i]][0])
        patch.set_alpha(0.6)

    ax.axhline(60, color="gray", ls="--", lw=1.2, label="60° threshold")
    ax.axhline(30, color="green", ls="--", lw=1.2, label="30° threshold")
    ax.axhline(57.0, color="red", ls=":", lw=1.5, label="Paper Mean (57.0°)")
    ax.set_ylabel("Final Angular Error (deg)", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")

def plot_shaping_effect_comparison(with_results: dict, without_results: dict, save_path: str):
    algos = list(with_results.keys())
    fig, axes = plt.subplots(1, len(algos), figsize=(6 * len(algos), 5), sharey=True)
    if len(algos) == 1: axes = [axes]
    iters = np.arange(1, 7)

    for ax, algo in zip(axes, algos):
        color, _ = COLORS[algo]
        me_w  = np.array([r["errors"] for r in with_results[algo]]).mean(axis=0)
        me_wo = np.array([r["errors"] for r in without_results[algo]]).mean(axis=0)

        ax.plot(iters, me_w,  "-o",  color=color,   lw=2, ms=7, label="With shaping")
        ax.plot(iters, me_wo, "--s", color="tomato", lw=2, ms=7, label="Without shaping")
        ax.axhline(60, color="gray", ls=":", lw=1)
        ax.set_xlabel("Iteration", fontsize=11)
        ax.set_title(algo, fontsize=12, fontweight="bold")
        ax.set_xticks(iters)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Angular Error (deg)", fontsize=11)
    fig.suptitle("Reward Shaping Effect — All Algorithms", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

def plot_shaping_convergence_comparison(with_results: dict, without_results: dict, save_path: str):
    algos = list(with_results.keys())
    n = len(list(with_results.values())[0])
    x = np.arange(len(algos))
    width = 0.35

    w_counts  = [sum(r["conv_30"] for r in with_results[a]) for a in algos]
    wo_counts = [sum(r["conv_30"] for r in without_results[a]) for a in algos]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, w_counts,  width, label="With shaping", color="#2ecc71", edgecolor="k", lw=0.5)
    bars2 = ax.bar(x + width/2, wo_counts, width, label="Without shaping", color="#e74c3c", edgecolor="k", lw=0.5)

    for b, v in zip(bars1, w_counts):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v}/{n}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    for b, v in zip(bars2, wo_counts):
        ax.text(b.get_x() + b.get_width()/2, v + 0.3, f"{v}/{n}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.axhline(19, ls="--", color="gray", lw=1.2, label="Paper (19/32)")
    ax.set_xticks(x)
    ax.set_xticklabels(algos, fontsize=11)
    ax.set_ylim(0, n + 3)
    ax.set_ylabel("# Subjects (< 30 deg)", fontsize=11)
    ax.set_title("Reward Shaping Impact on Convergence — All Algorithms", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved: {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Compare all 4 RL models")
    parser.add_argument("--data_root", default=r".\deap-dataset\metadata_xls")
    parser.add_argument("--output_dir", default="results_compare")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--grid_search", action="store_true")
    parser.add_argument("--grid_folds", type=int, default=10)
    parser.add_argument("--grid_episodes", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    csv_path = os.path.join(args.data_root, "emotion_summary.csv")
    if os.path.isfile(csv_path):
        ql._init_globals(csv_path)
        sarsa._init_globals(csv_path)
        dql._init_globals(csv_path)
        dsarsa._init_globals(csv_path)
    else:
        print(f"WARN: {csv_path} not found. Using synthetic data fallback.")
        synthetic_centers = {
            "happy": (0.9, 0.15), "joy": (0.85, 0.6), "fun": (0.55, 0.35),
            "exciting": (0.6, 0.65), "love": (0.5, -0.3), "cheerful": (0.45, -0.5),
            "lovely": (0.4, -0.52), "sentimental": (-0.15, -0.7), "mellow": (-0.2, -0.82),
            "depressing": (-0.25, -0.4), "sad": (-0.5, -0.02), "hate": (-0.5, 0.15),
            "terrible": (-0.52, 0.28), "shock": (-0.5, 0.85), "melancholy": (-0.8, -0.45),
        }
        for mod in [ql, sarsa, dql, dsarsa]:
            mod.EMOTION_CENTERS = synthetic_centers
            mod.EMOTION_NAMES = list(synthetic_centers.keys())
            mod.EMOTION_INDEX = {n: i for i, n in enumerate(mod.EMOTION_NAMES)}
            mod.N_EMOTIONS = len(mod.EMOTION_NAMES)
            mod.TARGET_VECTOR = np.array(synthetic_centers[mod.TARGET_EMOTION])

    ratings_csv = os.path.join(args.data_root, "participant_ratings.csv")
    if os.path.isfile(ratings_csv):
        subjects = ql.load_subjects_from_ratings(ratings_csv)
    else:
        subjects = ql.synthetic_subjects(32)

    ALGOS = {
        "Q-Learning": ql,
        "SARSA": sarsa,
        "Double Q-Learning": dql,
        "Double SARSA": dsarsa
    }

    params_with = {a: {"alpha": 0.1, "gamma": 0.6, "epsilon": 0.1} for a in ALGOS}
    params_without = {a: {"alpha": 0.1, "gamma": 0.6, "epsilon": 0.1} for a in ALGOS}

    if args.grid_search:
        print("\n=== GRID SEARCH ===")
        for name, mod in ALGOS.items():
            print(f"\\n[{name}] Grid search (with shaping)...")
            params_with[name] = mod.grid_search(subjects, n_folds=args.grid_folds, n_episodes=args.grid_episodes, use_reward_shaping=True)
            print(f"[{name}] Grid search (without shaping)...")
            params_without[name] = mod.grid_search(subjects, n_folds=args.grid_folds, n_episodes=args.grid_episodes, use_reward_shaping=False)

    with_results = {}
    without_results = {}

    print("\n=== EVALUATION ===")
    for name, mod in ALGOS.items():
        print(f"\n--- {name} (With Shaping) ---")
        with_results[name] = mod.leave_one_subject_out(subjects, **params_with[name], n_episodes=args.episodes, use_reward_shaping=True)
        print(f"\n--- {name} (Without Shaping) ---")
        without_results[name] = mod.leave_one_subject_out(subjects, **params_without[name], n_episodes=args.episodes, use_reward_shaping=False)

    print_master_summary(with_results, "With Reward Shaping")
    print_master_summary(without_results, "Without Reward Shaping")

    print("\nGenerating comparison plots ...")
    plot_comparison_angular_error(with_results, os.path.join(args.output_dir, "compare_angular_error_with.png"), "Mean Angular Error [With Shaping]")
    plot_comparison_convergence_bar(with_results, os.path.join(args.output_dir, "compare_convergence_bar_with.png"), "Convergence Criteria [With Shaping]")
    plot_final_error_boxplot(with_results, os.path.join(args.output_dir, "compare_final_error_box_with.png"), "Final Error Distribution [With Shaping]")

    plot_comparison_angular_error(without_results, os.path.join(args.output_dir, "compare_angular_error_without.png"), "Mean Angular Error [Without Shaping]")
    plot_comparison_convergence_bar(without_results, os.path.join(args.output_dir, "compare_convergence_bar_without.png"), "Convergence Criteria [Without Shaping]")
    plot_final_error_boxplot(without_results, os.path.join(args.output_dir, "compare_final_error_box_without.png"), "Final Error Distribution [Without Shaping]")

    plot_shaping_effect_comparison(with_results, without_results, os.path.join(args.output_dir, "compare_shaping_effect.png"))
    plot_shaping_convergence_comparison(with_results, without_results, os.path.join(args.output_dir, "compare_shaping_convergence.png"))

    for name, mod in ALGOS.items():
        base = name.replace(" ", "").replace("-", "").lower()
        mod.plot_reward_shaping_comparison(with_results[name], without_results[name], os.path.join(args.output_dir, f"{base}_reward_shaping.png"), name)
        mod.plot_angular_error(with_results[name], os.path.join(args.output_dir, f"{base}_angular_error.png"), name)
        mod.plot_all_subjects_trajectories(with_results[name], os.path.join(args.output_dir, f"{base}_all_trajectories.png"), name)
        mod.plot_angular_error(without_results[name], os.path.join(args.output_dir, f"{base}_angular_error_no_shaping.png"), name)
        mod.plot_all_subjects_trajectories(without_results[name], os.path.join(args.output_dir, f"{base}_all_trajectories_no_shaping.png"), name)

    print(f"\nDONE. All results saved to: {args.output_dir}/")

if __name__ == "__main__":
    main()
