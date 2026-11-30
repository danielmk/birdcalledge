# -*- coding: utf-8 -*-
"""
Which sites go to training, which to tuning, which are not touched until the end.

A Ruddy Kingfisher holds a territory. A site recorded across eight years is
plausibly the same bird in the same trees, so splitting by sample -- or even by
recording -- leaves it on both sides of the split, and the resulting number
says how well the network recognises a bird it has already heard rather than
how well it generalises. Everything here is therefore grouped by site.

The three-way split exists because a test set is only untouched if nothing is
ever chosen on it. Epochs, thresholds, architectures and spike-count rules all
get decided on the tuning fold; the test fold is read once, at the end.

  train  folds 0, 1 and 3    12 sites
  tune   fold 4              YONAFR OKUFR KURASHIKIOP HENTONAOP
  test   fold 2              KEMINFR GESASHIOP MANABIFR YACHOOP

Fold 4 is the tuning fold because it is already spent: every threshold sweep in
this project so far was read off YONAFR_20210731_070000 and
KURASHIKIOP_20170718_060000. Naming it the tuning fold makes that explicit
instead of pretending those decisions never happened.

Fold 2 is the test fold, and also the one whose recordings are annotated end to
end for the continuous evaluation (see annotation.py). Four separate
localities, a mix of forest and open sites, and nothing in it has been looked
at during development.

The five folds hold 446, 437, 445, 441 and 431 quality 2+ calls, so any of them
can serve as the test fold in a cross-validated robustness check without the
numbers resting on wildly different amounts of data.
"""

#: The 20 sites that hold calls rated 2 or better, in five site-grouped folds.
#: Built greedily from the call counts, largest site first into whichever fold
#: was smallest. GENKAOP, HEIWAOP and OYAMAOP are absent because they hold no
#: call rated 2 or better; their audio can still serve as negatives.
SITE_FOLDS = (
    ('OISTFR', 'SUEYOSHIFR', 'SENBARUOP', 'OISTOP'),                # 446 calls
    ('TAKEYANBARUF', 'UEHARAFR', 'SEFAFR', 'CHATANOP'),             # 437
    ('KEMINFR', 'GESASHIOP', 'MANABIFR', 'YACHOOP'),                # 445
    ('NAGOFR', 'KATSUUDAKEFR', 'NAKAGUSUKUFR', 'TAMAGUSUKUFR'),     # 441
    ('YONAFR', 'OKUFR', 'KURASHIKIOP', 'HENTONAOP'),                # 431
)

N_FOLDS = len(SITE_FOLDS)

TEST_FOLD = 2
TUNE_FOLD = 4
TRAIN_FOLDS = tuple(i for i in range(N_FOLDS) if i not in (TEST_FOLD, TUNE_FOLD))

#: The fold whose recordings are annotated end to end. The same fold as the
#: test fold by design: one held-out group of sites, seen two ways.
CONTINUOUS_FOLD = TEST_FOLD

SPLITS = ('train', 'tune', 'test')


def fold_sites(fold):
    """The sites of one fold, by index into SITE_FOLDS."""
    if not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold must be 0..{N_FOLDS - 1}, not {fold}")

    return list(SITE_FOLDS[fold])


def site_fold(site):
    """Which fold a site belongs to, or None if it holds no usable call."""
    for i, sites in enumerate(SITE_FOLDS):
        if site in sites:
            return i

    return None


def split_sites(split):
    """The sites of one split, as a flat list."""
    return [s for f in folds_of_split(split) for s in SITE_FOLDS[f]]


def folds_of_split(split):
    """Which folds make up 'train', 'tune' or 'test'."""
    if split == 'train':
        return list(TRAIN_FOLDS)
    if split == 'tune':
        return [TUNE_FOLD]
    if split == 'test':
        return [TEST_FOLD]

    raise ValueError(f"split must be one of {SPLITS}, not {split!r}")


def site_split(site):
    """'train', 'tune', 'test', or None for a site in no fold.

    A site in no fold is one that contributed no call good enough to use. Its
    audio is still real Okinawa sound and makes a usable negative, but it
    cannot be put in a split by this rule, so the caller decides what to do
    with it rather than having it quietly land somewhere.
    """
    fold = site_fold(site)
    if fold is None:
        return None
    if fold == TEST_FOLD:
        return 'test'
    if fold == TUNE_FOLD:
        return 'tune'

    return 'train'


def summarise():
    """One line per split, for a script to print before it starts work."""
    return '\n'.join(
        f"  {s:6s} fold(s) {folds_of_split(s)}: {' '.join(split_sites(s))}"
        for s in SPLITS)
