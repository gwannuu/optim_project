# Studies

One directory per question. The question and what is expected are written at the top of the study's
`sweep.py` or measurement script, `run.sh` lists the commands that were run, and outputs go to
`results/` inside the directory (not tracked).

| study | question | status | finding |
|---|---|---|---|
| `01_lr_search_rl` | Which learning rate does each optimizer need for IQL on cube-single? | done (server1) | Six values per optimizer, one seed, 200k steps: SGD 1e-3 (0.40), Adam 1e-4 (0.94), AdamW 3e-4 (0.97), Muon 1e-4 (0.98), success averaged over the last two evaluations; all interior. SGD learns only at 1e-3 and diverges from 3e-3. Muon is above 0.74 at 50k steps for lr 3e-5 to 1e-3, Adam and AdamW reach at most 0.60 there. |
| `02_lr_search_cifar` | Same on CIFAR-10. | done (server1) | SGD 1e-1 (86.5%), Adam 1e-2 (86.6%), AdamW 3e-3 (86.5%), Muon 1e-2 (90.8%); all interior. The useful range is about 30x higher than for IQL for Adam and 100x for Muon and SGD. |
| `03_step_time` | Time of one IQL step per optimizer and width. | done | On server1 Adam and Muon are not separated below width 1024, unlike on the desktop. See 04. |
| `04_step_time_breakdown` | Where does the step time go, and why is a faster GPU not faster? | done (desktop, server1) | H1 holds on server1 up to width 512 for Adam (70-85% of the step is outside the GPU) but on the desktop only at 128. H2 consistent: the host floor is 2.5 ms on the Xeon and 1.1 ms on the i9; sampling itself is negligible. H3 rejected: logging adds under 0.2 ms per step and does not explain the 4.3 ms of study 03. H4 holds: the GPU-only Muon/Adam ratio is the same on both machines (3x at 256, 5x at 512, 19x at 2048). H5 holds: for the full step it is 1.9x and 4.8x on the desktop but 1.2x and 1.4x on server1 at widths 256 and 512. CPU and GPU both differ between the two machines; a same-GPU machine is still missing. |
| `05_muon_variants` | Does the orthogonalization method change what IQL learns? | not run | |
| `06_main_rl` | Does Muon train IQL better than Adam, per step and per unit of time? | not run | |
| `07_main_cifar` | Same on CIFAR-10, as the supervised reference. | not run | |
| `08_width` | How do the benefit and the cost of Muon change with the width? | not run | |
