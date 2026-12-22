# birdcalledge: Ruddy Kingfisher detection on a neuromorphic chip

Code for the paper on detecting the Ruddy Kingfisher (*Halcyon coromanda*) in
OKEON field recordings with a spiking neural network trained for, and run on,
the SynSense XyloAudio 3.

- `birdcalledge/`: the package (data, folds, network, training, annotation).
- `scripts/`: every step from the raw recordings to the paper's figures and tables.
- `scripts/figures.md`: what each figure shows, and **"Reproducing the paper"**,
  the ordered commands from the archived data to every figure and table.

This branch holds only the code behind the paper's results. The full
development history (earlier model versions and experiments) is in git tag
`development-history`.
