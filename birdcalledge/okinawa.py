# -*- coding: utf-8 -*-
"""
Which BirdNET species labels name birds that actually live in Okinawa.

Every clip in the datasets is OKEON Okinawa audio that BirdNET labelled at
confidence >= 0.8. BirdNET ran over its full global species set with no
location or species-list filter (process_birdnet_survey.py passes only top_k
and a confidence threshold), so an ambiguous local sound can come back as a
Neotropical antbird. A label naming a species that does not occur here is
therefore a misidentification of some Okinawa sound: the audio is real, the
species name is not.

That matters in two different ways, and they pull in opposite directions:

  * As training negatives the clips are fine, and in fact useful -- they are
    real local sound that BirdNET found confusing, which is exactly what a
    detector should learn to reject. What is not fine is weighting them by
    species prevalence, because that weights by the structure of BirdNET's
    errors. Pool them into one class instead, with pool_off_range().

  * As validation they are not usable per species. Quoting a false positive
    rate "on Black-faced Antthrush" claims something about a bird that has
    never been to Japan. Drop them from the per-species evaluation with
    okinawa_mask().

Status comes from McWhirter, D. W., Ikenaga, H., Iozawa, H., Shoyama, M. &
Takehara, K. (1996) "A Check-list of the Birds of Okinawa Prefecture, with
Notes on Recent Status including Hypothetical Records", Bulletin of Okinawa
Prefectural Museum 22: 33-152. It runs to 418 numbered entries and includes
vagrants and hypothetical records, so absence from it is a strong statement.
Two limits of that source are carried in the notes below: it predates several
taxonomic splits, so a current name can be absent while the bird is present
(Swinhoe's White-eye, Asian Tit), and it predates the feral peafowl of the
southern Ryukyus, which is why Indian Peafowl is the one call here that is
genuinely arguable.

'nonbird' marks the insects and amphibians, which are Okinawan but outside the
scope of a bird checklist, and are kept separate so that a per-species table
can report them as such.
"""
import numpy as np

from .data import CONTEXT_SPECIES, NOISE_SPECIES

#: what off-range labels are pooled into for training
OFF_RANGE_LABEL = 'Off-range (BirdNET misidentification)'

#: labels that are not species at all and pass through every helper unchanged
NON_SPECIES = (NOISE_SPECIES, CONTEXT_SPECIES)

#: species -> (status, note). 'yes' on the checklist or a current name for
#: something on it, 'nonbird' Okinawan but not a bird, 'no' absent from the
#: checklist and outside the species' world range.
STATUS = {
    'Ruddy Kingfisher':           ('yes', 'the target'),

    # --- on the checklist, or the modern name of something on it
    'Okinawa Rail':               ('yes', 'endemic'),
    'Okinawa Woodpecker':         ('yes', 'endemic, listed as Sapheopipo noguchii'),
    'Okinawa Robin':              ('yes', 'endemic'),
    'Ryukyu Scops Owl':           ('yes', 'resident'),
    'Ryukyu Minivet':             ('yes', 'resident'),
    'Black Paradise Flycatcher':  ('yes', 'breeder'),
    'Brown-eared Bulbul':         ('yes', 'resident'),
    'Japanese Bush Warbler':      ('yes', 'resident'),
    'Japanese Pygmy Woodpecker':  ('yes', 'listed as Dendrocopos kizuki'),
    'Large-billed Crow':          ('yes', 'resident, entry 418'),
    'Northern Boobook':           ('yes', 'breeder'),
    'Oriental Turtle Dove':       ('yes', 'resident'),
    'Warbling White-eye':         ('yes', 'resident, Zosterops japonicus, entry 371'),
    "Swinhoe's White-eye":        ('yes', 'split from Z. japonicus after 1996'),
    'Varied Tit':                 ('yes', 'resident'),
    'White-breasted Waterhen':    ('yes', 'resident'),
    'Zitting Cisticola':          ('yes', 'resident'),
    'Black Wood Pigeon':          ('yes', 'resident'),
    'Pale-legged Leaf Warbler':   ('yes', 'rare migrant, entry 350'),
    'Common Kingfisher':          ('yes', 'resident'),
    'Black-crowned Night Heron':  ('yes', 'resident'),
    'Lesser Cuckoo':              ('yes', 'migrant breeder'),
    'Light-vented Bulbul':        ('yes', 'locally common resident, entry 307'),
    'Great Tit':                  ('yes', 'common resident as P. m. okinawae, entry 370'),
    'Asian Tit':                  ('yes', 'current name for the P. major complex here'),
    'Eurasian Bittern':           ('yes', 'uncommon winter visitor, entry 037'),
    'Red-breasted Flycatcher':    ('yes', 'rare winter visitor, entry 359'),
    'Rook':                       ('yes', 'uncommon migrant and winter visitor, entry 416'),

    # --- Okinawan, but not birds
    'American Bullfrog':          ('nonbird', 'introduced, established in Japan'),
    'Paddy Field Frog':           ('nonbird', 'native'),
    'Black Giant Cicada':         ('nonbird', 'native'),
    'Large Brown Cicada':         ('nonbird', 'native'),
    'Meimuna oshimensis':         ('nonbird', 'native Ryukyu cicada'),
    'Japanese Burrowing Cricket': ('nonbird', 'native'),

    # --- absent from the checklist and out of range: Neotropics
    'Black-faced Antthrush':      ('no', 'Neotropics'),
    'Green-backed Sparrow':       ('no', 'Central America'),
    'Long-tailed Manakin':        ('no', 'Central America'),
    'Chestnut-crowned Antpitta':  ('no', 'Andes'),
    'Rufous-tailed Jacamar':      ('no', 'Neotropics'),
    'Spot-backed Antbird':        ('no', 'Amazonia'),
    'Dusky Antbird':              ('no', 'Neotropics'),
    'White-necked Thrush':        ('no', 'Neotropics'),
    'Oilbird':                    ('no', 'Neotropics, cave roosting'),

    # --- North America
    'Great Horned Owl':           ('no', 'Americas'),
    'Eastern Screech Owl':        ('no', 'North America'),
    'Northern Pygmy Owl':         ('no', 'North America'),
    'Common Poorwill':            ('no', 'western North America'),
    'Carolina Wren':              ('no', 'eastern North America'),
    'American Crow':              ('no', 'North America'),
    'Fish Crow':                  ('no', 'eastern North America'),
    'Evening Grosbeak':           ('no', 'North America'),
    'Grey-cheeked Thrush':        ('no', 'North America, absent from the checklist'),
    'Red-breasted Nuthatch':      ('no', 'North America'),
    'Northern Flicker':           ('no', 'North America'),
    'Pileated Woodpecker':        ('no', 'North America'),
    'Eastern Wood Pewee':         ('no', 'eastern North America'),
    "Hutton's Vireo":             ('no', 'western North America'),
    'Common Loon':                ('no', 'absent, only G. stellata and G. arctica listed'),

    # --- Western Palearctic
    'Common Nightingale':         ('no', 'Europe and West Asia'),
    'Eurasian Golden Oriole':     ('no', 'Europe and West Asia, only O. chinensis listed'),
    'European Green Woodpecker':  ('no', 'Europe'),
    "Savi's Warbler":             ('no', 'Europe and West Asia'),
    'Tawny Owl':                  ('no', 'Europe and West Asia, no Strix on the checklist'),

    # --- elsewhere in Asia and Australasia
    'Torresian Crow':             ('no', 'Australia and New Guinea'),
    'Rufous-capped Babbler':      ('no', 'Taiwan and China, no Timaliidae on the checklist'),
    'Great Barbet':               ('no', 'Himalaya and southern China'),
    'Large Hawk-Cuckoo':          ('no', 'continental Asia, no Hierococcyx on the checklist'),
    'Northern Raven':             ('no', 'Japan only north of the Ryukyus'),
    'Indian Peafowl':             ('no', 'absent from the checklist; feral birds in the '
                                         'southern Ryukyus postdate it'),
}


def status(name, default=None):
    """'yes', 'nonbird', 'no', or default for a label that is not a species."""
    if name in NON_SPECIES:
        return 'nonspecies'

    if default is None and name not in STATUS:
        raise KeyError(
            f"{name!r} has no Okinawa status. Add it to STATUS, with the checklist "
            f"entry or the world range that justifies the call.")

    return STATUS.get(name, (default,))[0]


def okinawa_mask(species, keep_nonbird=True, keep_nonspecies=True):
    """Boolean mask over an array of labels, True for what belongs in Okinawa.

    Off-range labels are the ones to drop from a per-species evaluation. Noise
    and context windows are not species and are kept by default, since dropping
    them would change what the negative set is rather than clean it up.
    """
    species = np.asarray(species)
    keep = {'yes'}
    if keep_nonbird:
        keep.add('nonbird')
    if keep_nonspecies:
        keep.add('nonspecies')

    return np.array([status(n) in keep for n in species], dtype=bool)


def pool_off_range(species):
    """The labels with every off-range one replaced by OFF_RANGE_LABEL.

    For weighting training negatives: the clips stay in, but they stop being
    treated as 35 separate species whose prevalence means anything, and become
    one class of local sound that BirdNET could not place.
    """
    species = np.asarray(species)

    return np.array([OFF_RANGE_LABEL if status(n) == 'no' else n for n in species])


def pool_weights(weights):
    """A {species: weight} map with every off-range species folded into one key.

    The pooled class inherits the sum of the weights it absorbs, so pooling
    changes how the share is spread within the class, not how big the class is.
    Without this the pooled label would miss the weight file entirely and fall
    to the floor, which would quietly drop those clips out of training rather
    than pool them.

    A weight file is written from the whole BirdNET survey and so names species
    no dataset contains. Those are left alone here rather than classified: an
    entry that never matches a sample is inert, and one that does match is
    caught by pool_off_range(), which is strict.
    """
    out = {}
    for name, w in weights.items():
        key = OFF_RANGE_LABEL if status(name, default='unknown') == 'no' else name
        out[key] = out.get(key, 0.0) + float(w)

    return out


def summarise(species):
    """{status: count} over an array of labels, for a quick look at a dataset."""
    species = np.asarray(species)
    out = {}
    for n in species:
        out[status(n)] = out.get(status(n), 0) + 1

    return out
