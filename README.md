# Pommitron

A write-up of **Pommitron**, a partly model-based PPO agent for the NeurIPS 2018 Pommerman competition, built by Robin Ranjit Singh Chauhan. Of about 100 submitted agents, 31 qualified for the tournament, and Pommitron ranked 20th of those 31.

- **Paper (PDF):** [paper/pommitron.pdf](paper/pommitron.pdf)
- **Paper (Markdown, the source):** [paper/pommitron.md](paper/pommitron.md)
- **Bibliography:** [bibliography.md](bibliography.md), 35 related works grouped by theme, with a note on each
- **Agent code:** [github.com/pathway/pommerman-lab](https://github.com/pathway/pommerman-lab) (branch `freshy`)
- **Design notes from 2018:** [pommerman-private wiki](https://github.com/pathway/pommerman-private/wiki/Home)

> **Authorship.** Robin Ranjit Singh Chauhan designed and wrote the Pommitron agent and all of its code himself, by hand, in 2018 (last change April 2019). No AI wrote any of the agent or its code.  
> Only the write-up and the bibliography in this repository were written by Claude (an AI assistant), in 2026, from the author's code and his December 2018 slides, and checked against the code.

## What the paper covers

- **Futron:** a separate CNN that predicts flames at several horizons, trained on frames the policy never sees (Histron), and fed to the policy as extra input.
- **Cirriculotron:** training regimes that fix the opponents, the environment settings and a weighted reward string.
- **Immortatron:** saving states from just before a loss and restarting training from them.
- The infrastructure, the results and limits, and lessons, including a reward-design gap: for most of 2018 the agent's own death was not penalised.

## Build

`paper/pommitron.md` is the only source of the text. `paper/build_pdf.sh` regenerates `bibliography.md` and builds the PDF (needs pandoc and xelatex).

## License

The write-up, the PDF and the bibliography are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (full text in [LICENSE](LICENSE)). Attribution: Robin Ranjit Singh Chauhan, "Pommitron", https://github.com/pathway/pommitron. The agent code in pommerman-lab keeps its own Apache 2.0 license.
