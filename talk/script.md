# Talk script: Do the claims for Muon hold in offline RL?

Planned 14:00 for a 15:00 slot, 2182 words at 155 words per minute, 14 slides. One paragraph per slide, written as full spoken sentences. The time at each heading is the time at which the slide starts.

**[Open `slides.html`, press `P` for present mode. `→` next slide, `←` previous, `Esc` leaves.]**

## 1. Title  <sub>0:00 → +20s</sub>

Hello everyone. In my paper review for this course I presented Muon. The claims made for it were all established in supervised learning. This project takes the same claims to a different domain, offline reinforcement learning, where Adam is the default and is rarely questioned, and compares Muon there with Adam, AdamW and SGD with momentum.

**[`→` → slide 2 "Three claims"]**

## 2. Three claims  <sub>0:20 → +50s</sub>

The Muon literature makes three claims, shown as three cards. The first card is the per-step claim. Muon reaches a given loss in fewer steps than Adam or SGD with momentum. The second card is the cost claim. The orthogonalization is done with a few Newton–Schulz iterations, which are only matrix products, so Muon also wins in wall-clock time. The third card is the approximation claim, which is the main result of Kim and Oh. Two or three Newton–Schulz iterations are enough, because the error factor goes to one doubly exponentially. The dark bar at the bottom states the problem. All of the evidence for these claims comes from supervised learning, on image classifiers and language models. The next slide gives the background that is needed to test them in offline reinforcement learning.

**[`→` → slide 3 "Background"]**

## 3. Background  <sub>1:10 → +65s</sub>

Two pieces of background are on this slide. The left box is Muon. It keeps a momentum of the gradient of each weight matrix, and the update is the polar factor of that momentum, which keeps the singular vectors and sets all singular values to one. In practice no SVD is computed. The lower half of the box is the Newton–Schulz iteration, a polynomial that is applied q times and pushes every singular value towards one. Two sets of coefficients appear in this talk. Jordan's coefficients, with five iterations, are what people use, and that is what Muon means in our main experiments. Kim and Oh's coefficients are the ones with a convergence proof. The right box is the offline RL setting. States, actions, rewards and next states are collected beforehand by a separate policy, and learning uses only that dataset. Implicit Q-learning trains a value function, a critic and a policy on it. The value function and the critic are regressed onto targets that are themselves networks, so the objective moves during training.

**[`→` → slide 4 "Why offline RL may differ"]**

## 4. Why offline RL may differ  <sub>2:15 → +70s</sub>

Three properties of offline RL could break the claims, and they are listed on the left. First, the target moves. The critic is trained by regression onto its own bootstrapped estimate, so the loss changes while the optimizer runs. Second, a lower training loss does not mean a better policy, and training longer can hurt, so we look at the success rate. Third, the networks are small multilayer perceptrons trained with a batch of 256. The box on the right shows why that matters for the cost. In it, m is the hidden width, B the batch size and q the number of Newton–Schulz iterations. The gradient of a layer costs about B times m squared, and the iterations cost about q times m cubed. The ratio, in the orange row, grows like q times m over B. In a convolutional network the same weight is reused at every image position, so the gradient dominates. In a multilayer perceptron nothing hides the orthogonalization. The prediction is that the cost claim is the one most at risk.

**[`→` → slide 5 "Setup"]**

## 5. Setup  <sub>3:25 → +90s</sub>

The left box is the offline RL problem. The algorithm is implicit Q-learning on the cube-single task from OGBench, shown in the picture. A robot arm has to place the red cube on the target, and the policy is learned from one million recorded transitions alone. A second task, antmaze-large, is run for Adam and Muon only. The networks have four hidden layers of width 512, and the metric is the success rate. The algorithm hyperparameters are the defaults of the FQL codebase and are never changed with the optimizer. The right box is a supervised reference, a small convolutional network on CIFAR-10. It is there because a difference between our RL results and the papers could also come from our implementation. The table is the protocol. Each of the four optimizers gets a grid of six learning rates, tuned on a separate seed, and everything else about an optimizer is fixed to the defaults of its paper. The final runs use four new seeds, with the same steps, batch size and network for every optimizer. The last row lists the two machines. The main IQL runs are on a server with a slower CPU and a faster GPU, and CIFAR-10 is on a desktop with a faster CPU and a slower GPU. The success rates do not depend on the machine, but the time of a step does, so it is measured on both.

**[`→` → slide 6 "Supervised reference: CIFAR-10"]**

## 6. Supervised reference: CIFAR-10  <sub>4:55 → +50s</sub>

The supervised reference reproduces the first two claims. The plot shows test accuracy against epochs, with Muon in orange and the three baselines in blue and gray. After five epochs Muon is at 87 percent while the others are between 59 and 66. After thirty epochs Muon is at 90.8 percent and the others are near 87, and the worst Muon seed is above the best seed of every other optimizer. The third number on the right is the cost. A Muon step takes 59.4 milliseconds and an Adam step takes 58.4, a difference of under two percent. So in the supervised setting, both the per-step claim and the cost claim hold in our code. The next slide puts the same four optimizers on the RL problem.

**[`→` → slide 7 "IQL per step"]**

## 7. IQL per step  <sub>5:45 → +85s</sub>

This is the success rate of IQL against gradient steps. The left panel is cube-single, with four seeds. At the first evaluation, at one hundred thousand steps, Adam, Muon and AdamW are all between 0.8 and 0.91, so the large early advantage seen on CIFAR-10 is not visible. The difference appears later. The orange curve stays near 0.9 until one million steps, and the two blue curves, Adam and AdamW, decline after half a million steps and end between 0.6 and 0.7. On this task Muon is not faster, but it is more stable. The right panel is a second task, antmaze-large, with Adam and Muon at the learning rate of cube-single, not tuned again. Both reach about 0.5, and then Muon collapses to almost zero in all three seeds, while Adam ends at 0.4. After these slides were made, we ran two smaller learning rates on this task. With a learning rate three times smaller, Muon does not collapse and ends at 0.61, above Adam at 0.39 with its best learning rate. So the collapse was the learning rate. Muon ends higher on both tasks when its learning rate fits, but it is more sensitive to that choice than Adam. These curves are per step, and the next slide measures what a step costs.

**[`→` → slide 8 "Cost of a step"]**

## 8. Cost of a step  <sub>7:10 → +90s</sub>

This slide measures one training step of IQL, for Adam in blue and Muon in orange, against the hidden width. The dashed lines are the GPU time, measured by chaining the updates on the GPU with no Python in between, and the solid lines are the full step as the training loop pays for it. The left panel is the desktop and the right panel is the server. The dashed lines confirm the prediction. On both machines Muon costs about five times as much as Adam at width 512 and nineteen times at 2048. The solid lines were not expected. On the server they are flat up to width 512. The step is limited by the host, that is by the Python loop, at about two and a half milliseconds. We call this the host floor, and the GPU time is hidden under it. So in the left table, at width 512, a Muon step costs 4.8 times an Adam step on the desktop, but only 1.4 times on the server. The right table follows Muon alone on the server. Its GPU time grows from 1.5 to 3.5 to 18.7 milliseconds, but the full step stays near three milliseconds up to width 512 and jumps only at 1024. The full step is about the larger of the host floor and the GPU time. The cost of Muon is real, and whether it is paid depends on the machine.

**[`→` → slide 9 "IQL per unit of time"]**

## 9. IQL per unit of time  <sub>8:40 → +35s</sub>

With those step times, the same runs can be plotted against wall-clock time on the server. One million steps take 42 minutes with Adam and 60 minutes with Muon. In the first few minutes Adam is slightly ahead, because it has done more steps. After that the ranking is the same as before. At 42 minutes, when Adam finishes, Muon is at 0.92 and Adam is at 0.64. So on this machine, at width 512, the cost does not change the conclusion. The next slide shows a case where it does.

**[`→` → slide 10 "Width"]**

## 10. Width  <sub>9:15 → +60s</sub>

Here the width is varied from 256 to 1024, for Adam and Muon, with three seeds and 300 thousand steps. The left panel is the success rate at the end of training. Muon stays near 0.95 and Adam near 0.85 at every width, so the per-step gap does not shrink as the network grows. The right panel takes the widest network and plots it against wall-clock time on the server, using the step times of the earlier slide. Adam, in blue, finishes its 300 thousand steps after 19 minutes, at the dotted line. Muon needs 94 minutes, and after 19 minutes it has done about 60 thousand steps and is still near 0.8, below Adam. At widths 256 and 512 the host floor hides the difference and Muon stays ahead. So at width 1024 Adam is the better choice per unit of time, and the width at which this flip happens depends on the CPU.

**[`→` → slide 11 "How much orthogonalization"]**

## 11. How much orthogonalization  <sub>10:15 → +60s</sub>

The third claim is about the approximation. Every Muon result so far used Jordan's coefficients with five iterations. Here we change the number of iterations, from one to five, in light to dark orange, and compare with the exact SVD in black. The left panel is per gradient step. Five iterations reach 0.85 and the exact SVD 0.89, the same within the seed spread, so an approximate orthogonalization is enough, which agrees with the paper. But three iterations reach 0.56, and one or two stay below 0.3. The right panel is the same runs against wall-clock time, on a logarithmic axis. A step with the exact SVD takes 119 milliseconds instead of 2.3, so the SVD needs 198 minutes for what five iterations do in 3.8. Dropping an iteration saves only 0.3 milliseconds per step. One caution is that all variants share the learning rate that was tuned for Jordan's coefficients with five iterations.

**[`→` → slide 12 "Why the coefficients differ"]**

## 12. Why the coefficients differ  <sub>11:15 → +55s</sub>

This slide shows why. The horizontal axis of the left panel is the relative stable rank of the update, defined under the figure. It is one for an orthogonal matrix and close to zero for a matrix of rank one. Orange is Jordan's coefficients and green is Kim and Oh's, both with one to five iterations, and the success rate rises with this quantity. The right panel shows how fast each set gets there. After five iterations Jordan's coefficients reach 0.26 and Kim and Oh's 0.06, which is where Jordan's are after three. The reason is in the formula. Each iteration multiplies a small singular value by about the first coefficient, 3.44 for Jordan's and 1.875 for Kim and Oh's. Kim and Oh's coefficients converge exactly to one, but slowly, and the critic gradient is close to rank one, so most singular values start small.

**[`→` → slide 13 "Limitations"]**

## 13. Limitations  <sub>12:10 → +60s</sub>

These results have clear limits, listed here. There are two tasks and one algorithm, with three or four seeds. On the second task the follow-up compared learning rates on the reported seeds, not on held-out ones, so the numbers are a case study and not a benchmark. The learning rates were tuned with one seed at 200 thousand steps. Only Adam was checked again over one million steps, and they were not tuned again for each width or for each Muon variant. One evaluation every hundred thousand steps is too coarse to compare early speed. Finally, the two machines differ in both the CPU and the GPU, so the host floor is attributed to the CPU without a clean comparison. Each of these is a specific experiment that can be added. In the repository every study states its hypotheses before it is run, so these would be added in the same way.

**[`→` → slide 14 "Takeaway"]**

## 14. Takeaway  <sub>13:10 → +50s</sub>

To sum up, the three cards return to the three claims. On the first, Muon is not faster than Adam and not much better at its peak. Its strength is stability over a long run, on cube-single and at every width we tried. The card shows a collapse on antmaze-large, but as I said, that was the learning rate. With a smaller one, Muon ends at 0.61 against 0.39. So its weaknesses are sensitivity to the learning rate, and wall-clock time, because in a small multilayer perceptron the orthogonalization is not cheap. On the third claim, an approximate orthogonalization is enough, but it needed four to five iterations. With two tasks and three or four seeds, we read this as the tendency we expect, not as an established result. Thank you.

**[Stay on slide 14 for questions. Backup slide A1 follows it: Adam with a smaller learning rate.]**
