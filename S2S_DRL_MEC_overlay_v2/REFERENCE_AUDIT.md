# Reference S2S / DRLTO audit

Reference upload SHA256:

`e7fb488ad0b3a52b0dc1c2017fd96d23820314fa5bba7adc8f24797c3af8e01b`

The uploaded `RLTaskOffloading-master.zip` identifies the associated method as
DRLTO from *Dependent Task Offloading for Edge Computing based on Deep
Reinforcement Learning* (IEEE Transactions on Computers, 2021).

Relevant public-code characteristics inspected before adaptation:

- TensorFlow 1.x implementation;
- sequence-to-sequence PPO policy;
- recurrent unit setting: `layer_norm_lstm`;
- `num_units=256`;
- `num_layers=2`;
- bidirectional encoder enabled;
- attention enabled;
- dropout `0` in the DRLTO entry point;
- stochastic sequence decoding for training and greedy decoding for evaluation;
- original environment uses its own resource model, QoE objective, graph files,
  and binary local/MEC action space;
- original training entry point uses 3000 PPO updates, which is **not** carried
  into the equal-budget main comparison.

The overlay is a clean-room PyTorch adaptation of the algorithmic structure; it
does not copy the TensorFlow implementation or its simulator.
