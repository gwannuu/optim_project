"""How many Newton-Schulz steps does Muon need in IQL when Jordan's coefficients are used?

Study 05 compared q = 5 steps of Jordan's coefficients with q = 1, 2, 3 steps of the Kim & Oh polynomial, so
the number of steps and the coefficients changed together. Here only q changes. The cost of the
orthogonalization is proportional to q whatever the coefficients are (study 04: at width 1024 the GPU part
of a step is 28 ms with three steps and 44 ms with five on the desktop), so every step that can be dropped
makes Muon cheaper.

Hypotheses
  H1  Fewer steps are enough with Jordan's coefficients: q = 3 reaches the success rate of q = 5 (0.88 over
      the last two evaluations in study 05) within the seed spread.
  H2  q = 1 is not enough: its success rate is clearly below that of q = 5.
  H3  The stable rank of the critic update relative to its rank (spectrum/critic_update_srank) grows with q,
      and the success rate follows it. Together with study 05 this would mean that what matters is how
      far the small singular values are lifted, not which polynomial lifts them.
  H4  (added after q = 1 to 4 were seen) Kim and Oh's coefficients with q = 4 and 5 lie on the same curve of
      success against the relative stable rank as Jordan's coefficients. In study 05 they only cover
      values below 0.03, where every variant fails, so the claim that the coefficients do not matter
      beyond this quantity rests on a narrow range.

Same settings as study 05: IQL on cube-single, width 256, 100k steps, learning rate of Jordan's Muon from
study 01, seeds 1-3. q = 5 is run again here (after q = 1 to 4, which were first compared with the q = 5
runs of study 05 from server1), so that all five values come from the same machine.
"""

from configs.sweeps import TUNED_LR, rl_run


def runs():
    lr = TUNED_LR['rl']['muon']
    return (
        [
            rl_run('cube-single', 'iql', 'muon', lr, seed, steps=100000, width=256, eval_interval=25000, ns_steps=q)
            for seed in [1, 2, 3]
            for q in [1, 2, 3, 4]
        ]
        + [
            rl_run('cube-single', 'iql', 'muon', lr, seed, steps=100000, width=256, eval_interval=25000, ns_steps=5)
            for seed in [1, 2, 3]
        ]
        + [
            rl_run(
                'cube-single', 'iql', 'muon_taylor', lr, seed, steps=100000, width=256, eval_interval=25000, ns_steps=q
            )
            for seed in [1, 2, 3]
            for q in [4, 5]
        ]
    )
