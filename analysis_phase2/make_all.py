"""Build every phase-2 figure from the extracted summaries.

    python analysis_phase2/make_all.py [--hosts x11 spark]

Figures are written to figures_phase2/.
"""
import sys

from summary import Summary


def main():
    D = Summary()
    print("loaded", len(D.metas), "entries,", len(D.arrs), "arrays")
    import fig_divergence
    import fig_predict
    import fig_response
    fig_divergence.make_all(D)
    fig_response.make_all(D)
    fig_predict.make_all(D)


if __name__ == "__main__":
    main()
