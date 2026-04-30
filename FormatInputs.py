import numpy as np
import h5py
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--fileName', type=str, default='', help='Name of file to process (without .h5 suffix)')
parser.add_argument('--fileDir', type=str,default='./', help='Location of generator output files')
parser.add_argument('--saveDir', type=str,default='./', help='Name of directory to save formatted files in')
parser.add_argument('--nEvents', type=int, default=-1, help='Number of events from file to process (-1 for all)')

flags = parser.parse_args()

saveDir = flags.saveDir

f = h5py.File(flags.fileDir + flags.fileName + ".h5")

fSize = flags.nEvents
totalEventsInFile = np.sum(f['sources']['n_events'][:])
if fSize == -1:
    fSize = totalEventsInFile
elif fSize > totalEventsInFile:
    print("Requested %d events with only %d events in file, aborting" % (fSize, totalEventsInFile))
    exit()

inputs = np.zeros((fSize, 13))
varNames = ['Enu', 'Q2', 'W', 'q0', 'q3']

for idx, v in enumerate(varNames):
    inputs[:, idx] = f['events'][v][0:fSize]

offsets = f['particles']['offsets'][0:(fSize + 1)]

# Load all particle data at once instead of slice-by-slice
max_offset = offsets[-1]
energies_all = f['particles']['E'][0:max_offset]
pz_all       = f['particles']['pz'][0:max_offset]
pdg_all      = f['particles']['pdg'][0:max_offset]

# Build a per-particle event index array, e.g. [0,0,0,1,1,2,2,2,...]
counts = np.diff(offsets)  # number of particles per event
event_idx = np.repeat(np.arange(fSize), counts)

for pdgIdx, pdgCode in enumerate([13, 2212, 211, -211]):
    mask = pdg_all == pdgCode
    if not np.any(mask):
        continue

    e_masked      = energies_all[mask]
    pz_masked     = pz_all[mask]
    ev_masked     = event_idx[mask]  # which event each particle belongs to

    # Among particles of this PDG type, find the leading (max energy) per event.
    # We do this by sorting so that within each event the highest energy comes last,
    # then taking the last occurrence per event (which is the max).
    sort_order    = np.lexsort((e_masked, ev_masked))  # sort by event, then energy
    e_sorted      = e_masked[sort_order]
    pz_sorted     = pz_masked[sort_order]
    ev_sorted     = ev_masked[sort_order]

    # Last particle in each event group is the leading one
    _, last_in_group = np.unique(ev_sorted, return_index=True)
    # np.unique returns first occurrence; we want last, so reverse the trick:
    unique_events, last_in_group = np.unique(ev_sorted[::-1], return_index=True)
    last_in_group = len(ev_sorted) - 1 - last_in_group

    lead_e  = e_sorted[last_in_group]
    lead_pz = pz_sorted[last_in_group]

    inputs[unique_events, 5 + pdgIdx * 2] = lead_e
    inputs[unique_events, 6 + pdgIdx * 2] = lead_pz / lead_e
    
weights = f['events']['wgt'][0:fSize]

nan_mask = np.isnan(inputs[:,2])
weights[nan_mask] = 0
inputs[nan_mask,2] = 0

np.save(saveDir + "%s_inputs.npy" % flags.fileName, inputs)
np.save(saveDir + "%s_weights.npy" % flags.fileName, weights)
