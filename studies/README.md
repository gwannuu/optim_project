# Studies

One directory per question. The question and what is expected are written at the top of the study's
`sweep.py` or measurement script, `run.sh` lists the commands that were run, and outputs go to
`results/` inside the directory (not tracked).

| study | question | status | finding |
|---|---|---|---|
| `01_lr_search_rl` | Which learning rate does each optimizer need for IQL on cube-single? | grid to be extended | Best value of SGD, Adam and Muon is the smallest one tried. SGD diverges from 3e-3. |
| `02_lr_search_cifar` | Same on CIFAR-10. | grid to be extended | Best value of every optimizer is the largest one tried. |
| `03_step_time` | Time of one IQL step per optimizer and width. | done | On server1 Adam and Muon are not separated below width 1024, unlike on the desktop. See 04. |
| `04_step_time_breakdown` | Where does the step time go, and why is a faster GPU not faster? | not run | |
| `05_muon_variants` | Does the orthogonalization method change what IQL learns? | not run | |
