"""Build the talk: talk/slides.html (single file, figures embedded) and talk/script.md.

    uv run python -m analysis.figures talk/media/   # figures from the study results
    uv run python talk/build.py

Slides and speaker notes live in SLIDES below, so the script and the notes under each slide cannot drift
apart. Timings are computed from the word count at 155 words per minute.

Every formula on a slide is written as LaTeX between dollar signs and typeset with KaTeX at build time (needs
node; KaTeX and its fonts are in talk/vendor/katex and end up inside slides.html).
"""

import base64
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
WORDS_PER_SECOND = 155 / 60
LIMIT_SECONDS = 15 * 60
KATEX = HERE / 'vendor' / 'katex'


def img(name, width):
    data = base64.b64encode((HERE / 'media' / f'{name}.png').read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="width:{width}px;display:block">'


def typeset(formulas):
    """Render LaTeX strings to KaTeX HTML with one call to node."""
    program = (
        "const katex=require('./katex.min.js');const f=JSON.parse(require('fs').readFileSync(0,'utf8'));"
        'console.log(JSON.stringify(f.map(t=>katex.renderToString(t,{throwOnError:true,output:"html"}))))'
    )
    out = subprocess.run(
        ['node', '-e', program], input=json.dumps(formulas), cwd=KATEX, text=True, capture_output=True, check=True
    )
    return json.loads(out.stdout)


def katex_css():
    """The KaTeX stylesheet with its woff2 fonts embedded."""

    def font(match):
        data = base64.b64encode((KATEX / 'fonts' / f'{match.group(1)}.woff2').read_bytes()).decode()
        return f'src:url(data:font/woff2;base64,{data}) format("woff2")'

    return re.sub(r'src:url\(fonts/([\w-]+)\.woff2\) format\("woff2"\)[^;}]*', font, (KATEX / 'katex.min.css').read_text())


SLIDES = [
    dict(
        title='Title',
        dark=True,
        html="""
  <div class="kicker">AI51101 · Optimization for AI · Team Project</div>
  <h1>Do the claims for Muon hold in offline RL?</h1>
  <p class="sub">Per step, per second, and per Newton–Schulz iteration</p>
  <p class="who">Gwanwoo Choi</p>""",
        notes="""Hello everyone. In my paper review for this course I presented Muon. The claims made for it were
all established in supervised learning. This project takes the same claims to a different domain, offline
reinforcement learning, where Adam is the default and is rarely questioned, and compares Muon there with
Adam, AdamW and SGD with momentum.""",
    ),
    dict(
        title='Three claims',
        sec='01 · QUESTION',
        html="""
  <h2>Three claims about Muon</h2>
  <div class="cards">
    <div class="card"><div class="n">1</div><h3>Better per step</h3><p>Reaches a given loss in fewer steps than Adam and SGD-M.</p></div>
    <div class="card"><div class="n">2</div><h3>Cheap</h3><p>Orthogonalization is a few matrix products, so Muon also wins in wall-clock time.</p></div>
    <div class="card"><div class="n">3</div><h3>A few iterations are enough</h3><p>2–3 Newton–Schulz iterations behave like the exact SVD <span class="src">(Kim &amp; Oh, ICLR 2026)</span>.</p></div>
  </div>
  <div class="bar">All of the evidence is from <b>supervised learning</b>: image classifiers and language models. <b>Does it carry over to offline RL?</b></div>""",
        notes="""The Muon literature makes three claims, shown as three cards. The first card is the per-step
claim. Muon reaches a given loss in fewer steps than Adam or SGD with momentum. The second card is the cost
claim. The orthogonalization is done with a few Newton–Schulz iterations, which are only matrix products, so
Muon also wins in wall-clock time. The third card is the approximation claim, which is the main result of Kim
and Oh. Two or three Newton–Schulz iterations are enough, because the error factor goes to one doubly
exponentially. The dark bar at the bottom states the problem. All of the evidence for these claims comes from
supervised learning, on image classifiers and language models. The next slide gives the background
that is needed to test them in offline reinforcement learning.""",
    ),
    dict(
        title='Background',
        sec='01 · QUESTION',
        html="""
  <h2>Background: Muon and implicit Q-learning</h2>
  <div class="two bg">
    <div class="pane rl"><div class="lbl">Muon, for each weight matrix $W_t$ with gradient $G_t$</div>
      <table class="steps">
        <tr><th>momentum</th><td>$M_t = \\beta M_{t-1} + (1-\\beta)\\,G_t$</td></tr>
        <tr><th>update</th><td>$W_{t+1} = W_t - \\eta\\,\\mathrm{Polar}(M_t)$</td></tr>
        <tr><th>polar factor</th><td>$\\mathrm{Polar}(M_t) = UV^\\top$, &nbsp;for the SVD $M_t = U\\Sigma V^\\top$</td></tr>
      </table>
      <div class="lbl sub2">In practice: $q$ Newton–Schulz iterations, no SVD</div>
      <table class="steps">
        <tr><th>start</th><td>$X_0 = M_t / \\lVert M_t\\rVert_F$</td></tr>
        <tr><th>iterate</th><td class="sm">$X_{k+1} = c_1X_k + c_3(X_kX_k^\\top)X_k + c_5(X_kX_k^\\top)^2X_k$</td></tr>
        <tr><th>Jordan's</th><td>$(c_1, c_3, c_5) = (3.4445,\\,-4.7750,\\,2.0315)$, &nbsp;$q = 5$</td></tr>
        <tr><th>Kim &amp; Oh's</th><td>$(c_1, c_3, c_5) = (15/8,\\,-5/4,\\,3/8)$, &nbsp;$q = 1, \\dots, 5$</td></tr>
      </table>
      <p class="from">As run: Nesterov momentum, scale $\\sqrt{\\max(1,\\,d_\\text{out}/d_\\text{in})}$.</p></div>
    <div class="pane ct"><div class="lbl">Offline RL with implicit Q-learning (IQL)</div>
      <table class="steps">
        <tr><th>data</th><td>$(s, a, r, s') \\sim \\mathcal{D}$, &nbsp;collected beforehand</td></tr>
        <tr><th>value $V_\\psi$</th><td>$L_V = \\mathbb{E}\\big[\\,\\lvert \\tau - \\mathbf{1}(u \\lt 0)\\rvert\\,u^2\\,\\big]$<br>$u = Q_{\\bar\\theta}(s,a) - V_\\psi(s)$</td></tr>
        <tr><th>critic $Q_\\theta$</th><td>$L_Q = \\mathbb{E}\\big[\\big(r + \\gamma V_\\psi(s') - Q_\\theta(s,a)\\big)^2\\big]$</td></tr>
        <tr><th>policy $\\pi_\\phi$</th><td class="tight">$L_\\pi = -\\,\\mathbb{E}\\big[\\min\\!\\big(e^{\\alpha (Q_\\theta(s,a) - V_\\psi(s))},\\,100\\big) \\log \\pi_\\phi(a \\mid s)\\big]$</td></tr>
      </table>
      <p class="from">All expectations are over $\\mathcal{D}$; there is no interaction with the environment during training. $Q_{\\bar\\theta}$ is a slowly updated copy of $Q_\\theta$. The targets of $V_\\psi$ and $Q_\\theta$ are other networks, so the objective moves.</p></div>
  </div>""",
        notes="""Two pieces of background are on this slide. The left box is Muon. It keeps a momentum of the
gradient of each weight matrix, and the update is the polar factor of that momentum, which keeps the singular
vectors and sets all singular values to one. In practice no SVD is computed. The lower half of the box is
the Newton–Schulz iteration, a polynomial that is applied q times and pushes every singular value towards
one. Two sets of coefficients appear in this talk. Jordan's coefficients, with five iterations, are what
people use, and that is what Muon means in our main experiments. Kim and Oh's coefficients are the ones with
a convergence proof. The right box is the offline RL setting. States, actions, rewards and next states are
collected beforehand by a separate policy, and learning uses only that dataset. Implicit Q-learning trains a
value function, a critic and a policy on it. The value function and the critic are regressed onto targets
that are themselves networks, so the objective moves during training.""",
    ),
    dict(
        title='Why offline RL may differ',
        sec='01 · QUESTION',
        html="""
  <h2>Why offline RL may differ</h2>
  <div class="split">
    <div class="rows">
      <div class="row"><b>The target moves.</b> The critic regresses onto its own bootstrapped estimate.</div>
      <div class="row"><b>Lower loss is not a better policy.</b> Training longer can hurt; the metric is the success rate.</div>
      <div class="row"><b>Small MLPs, batch 256.</b> Each weight is used once per sample.</div>
    </div>
    <div class="costbox">
      <div class="lbl">Cost of one dense layer per step</div>
      <p class="legend">$m$: hidden width (512) &nbsp;·&nbsp; $B$: batch size (256) &nbsp;·&nbsp; $q$: Newton–Schulz iterations (5)</p>
      <table>
        <tr><td>gradient (forward + backward)</td><td>$\\propto B\\,m^2$</td></tr>
        <tr><td>$q$ Newton–Schulz iterations</td><td>$\\propto q\\,m^3$</td></tr>
        <tr class="hl"><td>ratio</td><td>$\\propto q\\,m/B$</td></tr>
      </table>
      <p>CNN: one weight is reused at every image position, so the gradient dominates.<br>MLP: nothing hides the $q\\,m^3$.</p>
    </div>
  </div>
  <p class="keyline">Prediction: the <b>cost claim</b> is the one most at risk, and more so for wider networks.</p>""",
        notes="""Three properties of offline RL could break the claims, and they are listed on the left. First,
the target moves. The critic is trained by regression onto its own bootstrapped estimate, so the loss changes
while the optimizer runs. Second, a lower training loss does not mean a better policy, and training longer
can hurt, so we look at the success rate. Third, the networks are small
multilayer perceptrons trained with a batch of 256. The box on the right shows why that matters for the cost.
In it, m is the hidden width, B the batch size and q the number of Newton–Schulz
iterations. The gradient of a layer costs about B times m squared, and the iterations cost about q times m
cubed. The ratio, in the orange row, grows like q times m over B. In a convolutional
network the same weight is reused at every image position, so the gradient dominates.
In a multilayer perceptron nothing hides the orthogonalization. The prediction is that the cost claim is the one most
at risk.""",
    ),
    dict(
        title='Setup',
        sec='02 · SETUP',
        html="""
  <h2>Setup: two offline RL tasks and a supervised reference</h2>
  <div class="two setup">
    <div class="pane rl task"><div><div class="lbl">Offline RL</div>
      <p><b>IQL</b> on OGBench <b>cube-single</b> (a robot arm places a cube) and <b>antmaze-large</b> (Adam and Muon only)</p>
      <p>MLP, 4 layers of width 512, batch 256 · metric: success rate</p>
      <p class="from">Offline data: 1M transitions · algorithm hyperparameters: FQL codebase defaults, same for every optimizer</p></div>
      <div class="shot">FIG:cube_single_crop:130</div></div>
    <div class="pane ct"><div class="lbl">Supervised reference</div>
      <p><b>CIFAR-10</b>, small CNN, 30 epochs</p>
      <p class="from">Same optimizer code; checks that the published claims reproduce.</p></div>
  </div>
  <table class="proto">
    <tr><th></th><th>SGD-M</th><th>Adam</th><th>AdamW</th><th class="muon">Muon (Jordan's coefficients, $q = 5$)</th></tr>
    <tr><td>learning-rate grid</td><td colspan="4" class="mid">6 values per optimizer, half a decade apart, tuned on seed 0 · final runs on seeds 1–4</td></tr>
    <tr><td>selected, IQL</td><td>$10^{-3}$</td><td>$10^{-4}$</td><td>$3\\times10^{-4}$</td><td>$10^{-4}$</td></tr>
    <tr><td>selected, CIFAR-10</td><td>$10^{-1}$</td><td>$10^{-2}$</td><td>$3\\times10^{-3}$</td><td>$10^{-2}$</td></tr>
    <tr><td>everything else</td><td colspan="4" class="mid">defaults of each optimizer's paper · Muon on weight matrices, Adam on biases and layer norm</td></tr>
    <tr><td>machines</td><td colspan="4" class="mid"><b>server</b> (Xeon 6348 + RTX 3090): main IQL runs · <b>desktop</b> (i9-14900 + RTX 3060): CIFAR-10, short IQL studies · step time on both</td></tr>
  </table>""",
        notes="""The left box is the offline RL problem. The algorithm is implicit Q-learning on the
cube-single task from OGBench, shown in the picture. A robot arm has to place the red cube on the target, and
the policy is learned from one million recorded transitions alone. A second task, antmaze-large, is run for
Adam and Muon only. The networks have four hidden layers of width 512, and the metric is the success rate. The
algorithm hyperparameters are the defaults of the FQL codebase and are never changed with the optimizer. The
right box is a supervised reference, a small convolutional network on CIFAR-10. It is there because a
difference between our RL results and the papers could also come from our implementation. The table is the
protocol. Each of the four optimizers gets a grid of six learning rates, tuned on a separate seed, and
everything else about an optimizer is fixed to the defaults of its paper. The final runs use four new seeds,
with the same steps, batch size and network for every optimizer. The last row lists the two machines. The
main IQL runs are on a server with a slower CPU and a faster GPU, and CIFAR-10 is on a desktop with a faster
CPU and a slower GPU. The success rates do not depend on the machine, but the time of a step does, so it is
measured on both.""",
    ),
    dict(
        title='Supervised reference: CIFAR-10',
        sec='03 · RESULTS',
        html="""
  <h2>Supervised reference: the claims reproduce on CIFAR-10</h2>
  <div class="fig">
    <div>FIG:cifar:500</div>
    <div class="facts">
      <div class="fact"><div class="big muon">90.8%</div><p>Muon after 30 epochs<br>others: 86.9–87.4%</p></div>
      <div class="fact"><div class="big muon">87%</div><p>Muon after 5 epochs<br>others: 59–66%</p></div>
      <div class="fact"><div class="big">+1.7%</div><p>time per step<br>59.4 ms vs 58.4 ms for Adam</p></div>
    </div>
  </div>
  <p class="keyline">In the supervised setting, <b>better per step</b> and <b>cheap</b> both hold in our code.</p>""",
        notes="""The supervised reference reproduces the first two claims. The plot shows test accuracy against epochs, with Muon in
orange and the three baselines in blue and gray. After five epochs Muon is at 87 percent while the others are
between 59 and 66. After thirty epochs Muon is at 90.8 percent and the others are near 87, and the worst Muon
seed is above the best seed of every other optimizer. The third number on the right is the cost. A Muon step
takes 59.4 milliseconds and an Adam step takes 58.4, a difference of under two percent. So in the supervised
setting, both the per-step claim and the cost claim hold in our code. The next slide puts the same four
optimizers on the RL problem.""",
    ),
    dict(
        title='IQL per step',
        sec='03 · RESULTS · CLAIM 1',
        html="""
  <h2>IQL per step: stable on one task, collapsing on the other</h2>
  <div class="pair">
    <div><div class="lbl">cube-single · tuned learning rates · 4 seeds</div>FIG:rl_steps:395
      <p class="cap">Last two evaluations: <span class="muon"><b>Muon</b> $0.90 \\pm 0.04$</span> · Adam $0.61 \\pm 0.16$</p></div>
    <div><div class="lbl">antmaze-large · learning rate not re-tuned · 3 seeds</div>FIG:task2_success:395
      <p class="cap">Last two evaluations: <span class="muon"><b>Muon</b> $0.05 \\pm 0.05$</span> · Adam $0.39 \\pm 0.21$</p></div>
  </div>
  <p class="keyline tight">Claim 1 does not hold in general: Muon is not faster, and <b>stable on cube-single but collapsing on antmaze-large.</b></p>""",
        notes="""This is the success rate of IQL against gradient steps. The left panel is cube-single, with four
seeds. At the first evaluation, at one hundred thousand steps, Adam, Muon and AdamW are all between 0.8 and
0.91, so the large early advantage seen on CIFAR-10 is not visible. The difference appears later. The orange
curve stays near 0.9 until one million steps, and the two blue curves, Adam and AdamW, decline after half a
million steps and end between 0.6 and 0.7. On this task Muon is not faster, but it is more stable. The right
panel is a second task, antmaze-large, with Adam and Muon at the learning rate of cube-single, not tuned
again. Both reach about 0.5, and then Muon collapses to almost zero in all three seeds, while Adam ends at
0.4. After these slides were made, we ran two smaller learning rates on this task. With a learning rate three
times smaller, Muon does not collapse and ends at 0.61, above Adam at 0.39 with its best learning rate. So the
collapse was the learning rate. Muon ends higher on both tasks when its learning rate fits, but it is more
sensitive to that choice than Adam. These curves are per step, and the next slide measures what a step costs.""",
    ),
    dict(
        title='Cost of a step',
        sec='03 · RESULTS · CLAIM 2',
        html="""
  <h2>What a step costs: GPU time and the host floor</h2>
  <div class="wide">FIG:cost:640</div>
  <div class="tables">
    <table class="ratio">
      <tr><th>Muon / Adam at width 512</th><th>desktop</th><th>server</th></tr>
      <tr><td>GPU time (dashed)</td><td>$5.1\\times$</td><td>$4.5\\times$</td></tr>
      <tr><td>full step (solid)</td><td class="muon">$\\mathbf{4.8\\times}$</td><td class="muon">$\\mathbf{1.4\\times}$</td></tr>
    </table>
    <table class="ratio">
      <tr><th>Muon on the server, ms per step</th><th>256</th><th>512</th><th>1024</th></tr>
      <tr><td>GPU time (dashed)</td><td>$1.5$</td><td>$3.5$ <span class="up">$\\times 2.3$</span></td><td>$18.7$ <span class="up">$\\times 5.4$</span></td></tr>
      <tr><td>full step (solid)</td><td class="muon">$\\mathbf{3.0}$</td><td class="muon">$\\mathbf{3.6}$</td><td class="muon">$\\mathbf{18.8}$</td></tr>
    </table>
  </div>
  <p class="def rule">GPU time (no Python between updates): gradient $\\propto B\\,m^2$ for both, plus Newton–Schulz $\\propto q\\,m^3$ for Muon</p>
  <p class="def rule">$\\text{full step}$ (real training loop) $\\approx\\; \\max(\\text{host floor},\\ \\text{GPU time})$, &nbsp; host floor $\\approx 2.5$ ms on the server, $\\approx 1.1$ ms on the desktop</p>
  <p class="keyline tight">The cost is real and grows with the width. <b>Whether it is paid depends on the CPU.</b></p>""",
        notes="""This slide measures one training step of IQL, for Adam in blue and Muon in orange, against the
hidden width. The dashed lines are the GPU time, measured by chaining the updates on the GPU with no Python
in between, and the solid lines are the full step as the training loop pays for it. The left panel is the
desktop and the right panel is the server. The dashed lines confirm the prediction. On both machines Muon
costs about five times as much as Adam at width 512 and nineteen times at 2048. The solid lines were not
expected. On the server they are flat up to width 512. The step is limited by the host, that is by the Python
loop, at about two and a half milliseconds. We call this the host floor, and the GPU time is hidden under it.
So in the left table, at width 512, a Muon step costs 4.8 times an Adam step on the desktop, but only 1.4
times on the server. The right table follows Muon alone on the server. Its GPU time grows from 1.5 to 3.5 to
18.7 milliseconds, but the full step stays near three milliseconds up to width 512 and jumps only at 1024.
The full step is about the larger of the host floor and the GPU time. The cost of Muon is real, and whether
it is paid depends on the machine.""",
    ),
    dict(
        title='IQL per unit of time',
        sec='03 · RESULTS · CLAIM 2',
        html="""
  <h2>IQL per unit of time, on the server</h2>
  <div class="fig">
    <div>FIG:rl_time:500</div>
    <div class="facts">
      <div class="fact"><div class="lbl">1M steps</div><p>Adam 42 min · <span class="muon"><b>Muon 60 min</b></span></p></div>
      <div class="fact"><div class="lbl">At 42 min</div><p><span class="muon"><b>Muon 0.92</b></span> · Adam 0.64</p></div>
      <div class="fact note"><p>Time = number of steps × full-step time, measured with the run alone on the machine.</p></div>
    </div>
  </div>
  <p class="keyline">At width 512 on this machine, the cost <b>does not change the ranking</b>.</p>""",
        notes="""With those step times, the same runs can be plotted against wall-clock time on the server. One
million steps take 42 minutes with Adam and 60 minutes with Muon. In the first few minutes Adam is slightly
ahead, because it has done more steps. After that the ranking is the same as before. At 42 minutes, when Adam
finishes, Muon is at 0.92 and Adam is at 0.64. So on this machine, at width 512, the cost does not change the
conclusion. The next slide shows a case where it does.""",
    ),
    dict(
        title='Width',
        sec='03 · RESULTS · CLAIM 2',
        html="""
  <h2>Wider networks: same gain per step, lost per unit of time</h2>
  <div class="wide">FIG:width:800</div>
  <p class="keyline tight">Width 1024 on the server: Adam finishes 300k steps in 19 min at 0.86; Muon needs 94 min and is near 0.8 after 19. <b>Adam wins per unit of time.</b></p>""",
        notes="""Here the width is varied from 256 to 1024, for Adam and Muon, with three seeds and 300 thousand
steps. The left panel is the success rate at the end of training. Muon stays near 0.95 and Adam near 0.85 at
every width, so the per-step gap does not shrink as the network grows. The right panel takes the widest
network and plots it against wall-clock time on the server, using the step times of the earlier slide. Adam,
in blue, finishes its 300 thousand steps after 19 minutes, at the dotted line. Muon needs 94 minutes, and
after 19 minutes it has done about 60 thousand steps and is still near 0.8, below Adam. At widths 256 and 512
the host floor hides the difference and Muon stays ahead. So at width 1024 Adam is the better choice per unit
of time, and the width at which this flip happens depends on the CPU.""",
    ),
    dict(
        title='How much orthogonalization',
        sec='03 · RESULTS · CLAIM 3',
        html="""
  <h2>How much orthogonalization is enough?</h2>
  <div class="wide">FIG:variants_curves:800</div>
  <p class="keyline tight">Jordan's coefficients with $q = 5$ match the exact SVD (0.85 vs 0.89) in 3.8 min instead of 198. <b>With fewer iterations the success rate drops.</b> <span class="src">Width 256, 3 seeds, 100k steps, same learning rate for all.</span></p>""",
        notes="""The third claim is about the approximation. Every Muon result so far used Jordan's
coefficients with five iterations. Here we change the number of iterations, from one to five, in light to
dark orange, and compare with the exact SVD in black. The left panel is per gradient step. Five iterations
reach 0.85 and the exact SVD 0.89, the same within the seed spread, so an approximate orthogonalization is
enough, which agrees with the paper. But three iterations reach 0.56, and one or two stay below 0.3. The right
panel is the same runs against wall-clock time, on a logarithmic axis. A step with the exact SVD takes 119
milliseconds instead of 2.3, so the SVD needs 198 minutes for what five iterations do in 3.8. Dropping an
iteration saves only 0.3 milliseconds per step. One caution is that all variants share the learning rate that
was tuned for Jordan's coefficients with five iterations.""",
    ),
    dict(
        title='Why the coefficients differ',
        sec='03 · RESULTS · CLAIM 3',
        html="""
  <h2>Why five iterations, and why the coefficients matter</h2>
  <div class="wide">FIG:variants_why:800</div>
  <p class="def">Relative stable rank: $\\rho(A) = \\lVert A\\rVert_F^2 \\,/\\, (d\\,\\lVert A\\rVert_{\\mathrm{op}}^2)$, with $d$ the smaller dimension of $A$. &nbsp; $\\rho = 1$: orthogonal &nbsp;·&nbsp; $\\rho = 1/d$: rank one</p>
  <p class="keyline tight">Each iteration multiplies a small singular value by about $c_1$: $3.44$ for Jordan's coefficients, $1.875$ for Kim &amp; Oh's. <b>Kim &amp; Oh's coefficients after 5 iterations are where Jordan's are after 3, and stay below 0.4.</b></p>""",
        notes="""This slide shows why. The horizontal axis of the left panel is the relative stable rank of the
update, defined under the figure. It is one for an orthogonal matrix and close to zero for a matrix of rank
one. Orange is Jordan's coefficients and green is Kim and Oh's, both with one to five iterations, and the
success rate rises with this quantity. The right panel shows how fast each set gets there. After five
iterations Jordan's coefficients reach 0.26 and Kim and Oh's 0.06, which is where Jordan's are after three.
The reason is in the formula. Each iteration multiplies a small singular value by about the first
coefficient, 3.44 for Jordan's and 1.875 for Kim and Oh's. Kim and Oh's coefficients converge exactly to one,
but slowly, and the critic gradient is close to rank one, so most singular values start small.""",
    ),
    dict(
        title='Limitations',
        sec='04 · LIMITATIONS',
        html="""
  <h2>What these results do not show</h2>
  <div class="lims">
    <div class="lim"><b>Two tasks, one algorithm.</b> 3–4 seeds; the second task has only Adam and Muon and no learning-rate search.</div>
    <div class="lim"><b>Learning rates.</b> Tuned with one seed at 200k steps. Only Adam was re-checked over 1M steps; not re-tuned per width or per Muon variant.</div>
    <div class="lim"><b>Early speed.</b> One evaluation per 100k steps is too coarse to rank it.</div>
    <div class="lim"><b>Two machines.</b> They differ in CPU and GPU, so the host floor has no clean comparison.</div>
  </div>
  <p class="keyline">Each study in the repository states its hypotheses before it is run, and each item above is one more study.</p>""",
        notes="""These results have clear limits, listed here. There are two tasks and one algorithm, with three or
four seeds. On the second task the follow-up compared learning rates on the reported seeds, not on held-out ones, so the numbers are a case study and not a benchmark. The learning rates were tuned with one seed at 200 thousand
steps. Only Adam was checked again over one million steps, and they were not tuned again for each width or
for each Muon variant.
One evaluation every hundred thousand steps is too coarse to compare early speed. Finally, the two machines
differ in both the CPU and the GPU, so the host floor is attributed to the CPU without a clean comparison. Each
of these is a specific experiment that can be added. In the repository every study states its hypotheses
before it is run, so these would be added in the same way.""",
    ),
    dict(
        title='Takeaway',
        dark=True,
        html="""
  <h2>Do the claims for Muon hold in offline RL?</h2>
  <div class="cards dk">
    <div class="card"><div class="n">1</div><h3>Better per step</h3><p><b>Not faster.</b> On cube-single more stable than Adam, over 1M steps (0.90 vs 0.61) and at every width; on antmaze-large it collapses (0.05 vs 0.39).</p></div>
    <div class="card"><div class="n">2</div><h3>Cheap</h3><p><b>Not in a small MLP.</b> $4.5$–$5.1\\times$ the GPU time at width 512, growing with the width; hidden or paid depending on the CPU.</p></div>
    <div class="card"><div class="n">3</div><h3>A few iterations are enough</h3><p><b>In part.</b> Approximate matches exact, but it took 4–5 iterations with Jordan's coefficients and 5 are not enough with Kim &amp; Oh's.</p></div>
  </div>
  <p class="final">Muon is not much better than Adam at its peak. Stability is its strength and wall-clock time its weakness, but antmaze-large shows the opposite, so this is a tendency, not an established result.</p>
  <p class="final2">On antmaze-large the learning rate was not tuned again; a search with smaller values is the next experiment.</p>
  <p class="repo">End of presentation · Code and all study records: <b>github.com/gwannuu/optim_project</b></p>""",
        notes="""To sum up, the three cards return to the three claims. On the first, Muon is not faster
than Adam and not much better at its peak. Its strength is stability over a long run, on cube-single and at
every width we tried. The card shows a collapse on antmaze-large, but as I said, that was the learning rate.
With a smaller one, Muon ends at 0.61 against 0.39. So its weaknesses are sensitivity to the learning rate,
and wall-clock time, because in a small multilayer perceptron the orthogonalization is not cheap. On the
third claim, an approximate orthogonalization is enough, but it needed four to five iterations. With two
tasks and three or four seeds, we read this as the tendency we expect, not as an established result. Thank
you.""",
    ),
]

# Shown only if a question asks for them. Not part of the script and not counted in the time.
BACKUP = [
    dict(
        title='Is the decline of Adam a learning-rate effect?',
        sec='BACKUP · STUDY 09',
        html="""
  <h2>Backup: is the decline of Adam a learning-rate effect?</h2>
  <div class="wide">FIG:adam_lr:860</div>
  <table class="ratio bk">
    <tr><th></th><th>peak</th><th>declines from</th><th>mean of 900k and 1M steps</th><th>held-out critic loss at 1M</th></tr>
    <tr><td>Adam, $10^{-4}$ (selected at 200k steps)</td><td>0.94</td><td>500k</td><td>$0.61 \\pm 0.16$</td><td>13.0</td></tr>
    <tr><td>Adam, $3\\times10^{-5}$ (next smaller value)</td><td>0.98</td><td>700k</td><td>$0.72 \\pm 0.11$</td><td>10.7</td></tr>
    <tr><td class="muon"><b>Muon, $10^{-4}$</b></td><td>0.99</td><td>none</td><td class="muon">$\\mathbf{0.90 \\pm 0.04}$</td><td>3.9</td></tr>
  </table>
  <p class="keyline tight">A smaller learning rate <b>delays the decline but does not remove it</b>. It keeps the weight norm as low as Muon does, so weight growth is not the cause. <span class="src">The two right panels were looked at after the fact.</span></p>""",
        notes="""Not spoken. Same settings as the main runs, seeds 1 to 4, only the learning rate of Adam differs.
The best Adam seed at the smaller learning rate (0.87) equals the worst Muon seed. See Q&A A2 and A3.""",
    ),
]

CSS = """
:root{--ink:#141C26;--text:#1E2630;--muted:#5E6B78;--line:#D9DEE4;--tint:#F3F5F7;--muon:#D97706;--muon-tint:#FDF3E4;
  --adam:#2F6DB0;--adam-tint:#EAF2FB;--head:Cambria,"Caladea",Georgia,serif;--body:Calibri,"Carlito",Arial,sans-serif}
*{box-sizing:border-box}
body{margin:0;background:#C9CED4;font-family:var(--body);color:var(--text)}
.toolbar{position:sticky;top:0;z-index:5;background:#1E2630;color:#E8ECF0;padding:8px 16px;font-size:14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.toolbar b{color:#F6B04A}
.toolbar button{font:inherit;background:#2E3A48;color:#E8ECF0;border:1px solid #475565;border-radius:4px;padding:3px 10px}
.deck{display:flex;flex-direction:column;align-items:center;gap:24px;padding:24px 8px 80px}
.wrap{width:960px}
.slide{width:960px;height:540px;background:#fff;position:relative;overflow:hidden;box-shadow:0 2px 10px rgba(0,0,0,.18);padding:36px 56px}
.slide.dark{background:var(--ink);color:#EEF1F4}
.num{position:absolute;right:24px;bottom:14px;font-size:13px;color:var(--muted)}
.sec{position:absolute;left:56px;bottom:14px;font-size:12.5px;color:var(--muted);letter-spacing:.05em}
h1,h2,h3{font-family:var(--head);margin:0;font-weight:700}
h2{font-size:31px;line-height:1.15;margin-bottom:18px}
p{margin:0}
.katex{font-size:1.08em;text-transform:none;letter-spacing:0;font-weight:400} .muon{color:var(--muon)} .src{color:var(--muted);font-size:.85em}
.notes{background:#FBFBFC;border:1px solid #B9C0C8;border-top:none;padding:12px 18px;font-size:15px;line-height:1.6;color:#2A333D}
.notes summary{font-weight:700;color:#46505B}
.notes .t{display:inline-block;background:#1E2630;color:#fff;border-radius:3px;padding:0 7px;font-size:12px;margin-left:6px}
.kicker{font-size:15px;letter-spacing:.12em;text-transform:uppercase;color:#9AA6B2;margin-top:70px}
h1{font-size:50px;line-height:1.1;margin-top:20px;max-width:760px}
.sub{font-size:22px;margin-top:22px;color:#F6B04A}
.who{position:absolute;left:56px;bottom:48px;font-size:17px;color:#9AA6B2}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:6px}
.card{background:var(--tint);border-radius:10px;padding:16px 18px;height:225px}
.card .n{width:34px;height:34px;border-radius:50%;background:var(--muon);color:#fff;font-weight:700;display:flex;align-items:center;justify-content:center;font-size:17px;margin-bottom:12px}
.card h3{font-size:23px;margin-bottom:8px}
.card p{font-size:17.5px;line-height:1.4}
.cards.dk .card{background:none;border:1px solid #33404E;height:250px}
.cards.dk .card p{color:#D5DCE3}.cards.dk .card p b{color:#F6B04A}
.bar{position:absolute;left:56px;right:56px;bottom:52px;background:var(--ink);color:#EEF1F4;border-radius:8px;padding:13px 18px;font-size:18px;line-height:1.4}
.bar b{color:#F6B04A}
.split{display:grid;grid-template-columns:1fr 390px;gap:26px}
.rows{display:flex;flex-direction:column;gap:12px}
.row{border:1px solid var(--line);border-radius:10px;padding:13px 16px;font-size:17.5px;line-height:1.4}
.costbox{background:var(--tint);border-radius:10px;padding:14px 18px;font-size:16px;line-height:1.45}
.lbl{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:6px}
.costbox .legend{font-size:14.5px;color:#46505B;margin:2px 0 6px}
.costbox table{border-collapse:collapse;width:100%;margin:4px 0 12px;font-size:17px}
.costbox td{padding:6px 4px;border-bottom:1px solid var(--line)}
.costbox td:last-child{text-align:right;font-weight:700;white-space:nowrap}
.costbox tr.hl td{color:var(--muon);font-weight:700;border-bottom:none;font-size:19px}
.keyline{position:absolute;left:56px;right:56px;bottom:44px;font-size:18px;line-height:1.4;border-top:1px solid var(--line);padding-top:10px}
.keyline.tight{bottom:38px;font-size:17px}
.ratio .up{font-size:12px;color:var(--muted)}
.def{text-align:center;font-size:14px;color:#46505B;margin-top:0}
.cost11{font-size:14px;margin-top:4px} .cost11 th,.cost11 td{padding:2px 12px} .def.rule{color:#1E2630;margin-top:2px}
.keyline b{color:var(--muon)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.pane{border-radius:10px;padding:13px 18px;font-size:17px;line-height:1.5}
.two.bg{grid-template-columns:1fr 1fr;gap:16px} .bg .pane{font-size:15.5px;line-height:1.4;padding:13px 16px} .bg .katex{font-size:1.02em}
.steps{border-collapse:collapse;width:100%} .steps th{text-align:left;font-weight:700;font-size:12.5px;color:#5E6B78;white-space:nowrap;padding:5.5px 12px 5.5px 0;vertical-align:middle;width:1%}
.steps td.sm .katex{font-size:.92em} .steps td.sm{white-space:nowrap} .steps td{padding:5.5px 0;border-bottom:1px solid rgba(0,0,0,.07)} .steps tr:last-child td{border-bottom:none} .bg .sub2{margin-top:10px} .bg .from{font-size:13px;color:#5E6B78;margin-top:8px;line-height:1.35}
.coef{border-collapse:collapse;width:100%;margin-top:8px;font-size:14.5px} .coef td{padding:4px 2px;border-top:1px solid #E9D9BD} .coef td:last-child{text-align:right;white-space:nowrap}
.two.setup{grid-template-columns:1.75fr 1fr} .two.setup+.proto{margin-top:8px;font-size:14.5px} .two.setup+.proto th,.two.setup+.proto td{padding:4px 8px} .two.setup .pane p{line-height:1.32} .two.setup .from{font-size:13px} .two.setup .pane{font-size:16px;padding:11px 16px} .pane.task{display:flex;gap:14px;align-items:center} .pane.task .shot img{border-radius:6px} .pane.task p{line-height:1.4}
.steps td.tight .katex{font-size:.88em} .steps td.tight{white-space:nowrap}
.pane.rl{background:var(--muon-tint)} .pane.ct{background:var(--adam-tint)}
.pane .from{font-size:13.5px;line-height:1.35;color:#5E6B78;margin-top:5px} .pane.rl .lbl{color:var(--muon)} .pane.ct .lbl{color:var(--adam)}
.proto{border-collapse:collapse;width:100%;margin-top:20px;font-size:16px}
.proto th,.proto td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:center}
.proto th{font-size:14.5px;color:var(--muted)} .proto th.muon{color:var(--muon)}
.proto td:first-child{text-align:left;font-weight:700;white-space:nowrap}
.proto td.mid{color:#46505B}
.fig{display:grid;grid-template-columns:500px 1fr;gap:26px;align-items:center}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:-10px;justify-items:center} .pair .lbl{margin-bottom:2px} .pair .cap{font-size:15px;margin-top:2px;text-align:center} .two-figs{justify-items:center;margin-top:-10px}
.facts{display:flex;flex-direction:column;gap:12px}
.fact{background:var(--tint);border-radius:10px;padding:10px 16px;font-size:16px;line-height:1.4}
.fact .big{font-family:var(--head);font-size:34px;font-weight:700;line-height:1.05}
.fact.note{background:none;border:1px dashed #AEB7C1;color:#46505B;font-size:14.5px}
.wide{display:flex;justify-content:center;margin-top:-6px}
.tables{display:flex;justify-content:center;gap:34px;margin-top:2px} .tables .ratio{margin:0;font-size:14.5px} .tables .ratio th,.tables .ratio td{padding:2px 12px}
.ratio{border-collapse:collapse;margin:4px auto 0;font-size:15px}
.ratio th,.ratio td{padding:3px 22px;border-bottom:1px solid var(--line);text-align:center}
.ratio.bk{margin-top:2px;font-size:14px} .ratio.bk th,.ratio.bk td{padding:3px 12px}
.ratio th{font-size:13px;color:var(--muted)} .ratio td:first-child,.ratio th:first-child{text-align:left}
.lims{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.lim{border:1px solid var(--line);border-radius:10px;padding:16px 18px;font-size:17.5px;line-height:1.42;height:138px}
.final2{position:absolute;left:56px;right:56px;bottom:30px;font-size:15.5px;color:#B8C2CC;line-height:1.35}
.final{position:absolute;left:56px;right:56px;bottom:80px;font-family:var(--head);font-size:23px;color:#F6B04A}
.dark h2{font-size:34px;margin-top:16px;margin-bottom:26px}
.repo{position:absolute;left:56px;right:56px;bottom:14px;font-size:14.5px;color:#9AA6B2} .repo b{color:#EEF1F4}
body.present{background:#000;overflow:hidden}
body.present .toolbar,body.present .notes{display:none}
body.present .deck{padding:0;gap:0;height:100vh;justify-content:center}
body.present .wrap{display:none} body.present .wrap.cur{display:block}
body.present .slide{box-shadow:none;transform-origin:center center}
"""

JS = """
document.querySelectorAll('.slide .num').forEach((n,i)=>{if(!n.textContent)n.textContent=i+1;});
const wraps=[...document.querySelectorAll('.wrap')]; let cur=0;
const present=()=>document.body.classList.contains('present');
function layout(){
  if(present()){const k=Math.min(innerWidth/960,innerHeight/540); wraps.forEach(w=>{w.style.zoom='';w.querySelector('.slide').style.transform=`scale(${k})`;});}
  else{const k=Math.min(1,(innerWidth-16)/960); wraps.forEach(w=>{w.style.zoom=k;w.querySelector('.slide').style.transform='';});}
}
function show(i){wraps.forEach(w=>w.classList.remove('cur')); cur=Math.max(0,Math.min(wraps.length-1,i)); wraps[cur].classList.add('cur');}
function enter(){document.body.classList.add('present'); show(cur); layout();}
function exit(){document.body.classList.remove('present'); layout();}
document.getElementById('pbtn').onclick=enter;
addEventListener('resize',layout); layout();
addEventListener('keydown',e=>{
  if(e.key==='p'||e.key==='P'){present()?exit():enter();}
  else if(present()&&(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown')){e.preventDefault();show(cur+1);}
  else if(present()&&(e.key==='ArrowLeft'||e.key==='PageUp')){show(cur-1);}
  else if(e.key==='Escape'&&present()){exit();}
});
addEventListener('click',e=>{if(present()){e.clientX>innerWidth/3?show(cur+1):show(cur-1);}});
"""


def words(text):
    return len(text.split())


def clock(seconds):
    return f'{int(seconds) // 60}:{int(seconds) % 60:02d}'


def main():
    formulas = sorted({f for slide in SLIDES + BACKUP for f in re.findall(r'\$(.+?)\$', slide['html'])})
    rendered = dict(zip(formulas, typeset(formulas)))
    body, script, elapsed, total_words = [], [], 0.0, 0
    for number, slide in enumerate(SLIDES, 1):
        notes = ' '.join(slide['notes'].split())
        seconds = round(words(notes) / WORDS_PER_SECOND / 5) * 5
        html = re.sub(r'FIG:(\w+):(\d+)', lambda m: img(m.group(1), int(m.group(2))), slide['html'])
        html = re.sub(r'\$(.+?)\$', lambda m: rendered[m.group(1)], html)
        sec = f'<div class="sec">{slide["sec"]}</div>' if slide.get('sec') else ''
        body.append(
            f'<div class="wrap"><section class="slide{" dark" if slide.get("dark") else ""}">{html}\n  {sec}'
            f'<div class="num"></div></section>\n<details class="notes" open><summary>Speaker notes '
            f'<span class="t">~{seconds}s</span> <span class="t">{clock(elapsed)}</span></summary>\n{notes}\n</details></div>'
        )
        script.append(f'## {number}. {slide["title"]}  <sub>{clock(elapsed)} → +{seconds}s</sub>\n\n{notes}\n')
        if number < len(SLIDES):
            script.append(f'**[`→` → slide {number + 1} "{SLIDES[number]["title"]}"]**\n')
        elapsed += seconds
        total_words += words(notes)

    for number, slide in enumerate(BACKUP, 1):
        notes = ' '.join(slide['notes'].split())
        html = re.sub(r'FIG:(\w+):(\d+)', lambda m: img(m.group(1), int(m.group(2))), slide['html'])
        html = re.sub(r'\$(.+?)\$', lambda m: rendered[m.group(1)], html)
        body.append(
            f'<div class="wrap"><section class="slide">{html}\n  <div class="sec">{slide["sec"]}</div>'
            f'<div class="num">A{number}</div></section>\n<details class="notes" open><summary>Backup slide '
            f'<span class="t">not in the script</span></summary>\n{notes}\n</details></div>'
        )

    assert elapsed <= LIMIT_SECONDS - 30, f'talk is {clock(elapsed)}, the target is 14:00'
    head = (
        f'# Talk script: Do the claims for Muon hold in offline RL?\n\nPlanned {clock(elapsed)} for a 15:00 slot, '
        f'{total_words} words at 155 words per minute, {len(SLIDES)} slides. One paragraph per slide, written as '
        'full spoken sentences. The time at each heading is the time at which the slide starts.\n\n'
        '**[Open `slides.html`, press `P` for present mode. `→` next slide, `←` previous, `Esc` leaves.]**\n'
    )
    (HERE / 'script.md').write_text(head + '\n' + '\n'.join(script) + '\n**[Stay on slide 14 for questions. Backup slide A1 follows it: Adam with a smaller learning rate.]**\n')
    toolbar = (
        f'<div class="toolbar"><span><b>{len(SLIDES)} slides · planned {clock(elapsed)} of 15:00</b> · '
        f'{total_words} words</span><button id="pbtn">Present (P)</button>'
        '<span style="color:#9AA6B2">→ / ← or click to move, Esc to leave</span></div>'
    )
    page = (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Muon in offline RL</title><style>{katex_css()}{CSS}</style></head>\n<body>{toolbar}\n<main class="deck">\n'
        + '\n'.join(body)
        + f'\n</main><script>{JS}</script></body></html>\n'
    )
    (HERE / 'slides.html').write_text(page)
    print(f'talk/slides.html, talk/script.md: {len(SLIDES)} slides, {total_words} words, planned {clock(elapsed)}')


if __name__ == '__main__':
    main()
