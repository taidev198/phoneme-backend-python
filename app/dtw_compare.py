import numpy as np
from dtw import dtw
import math

def mfcc_dtw_distance(mfcc_ref, mfcc_hyp):
    # ensure numpy arrays
    ref = np.array(mfcc_ref)
    hyp = np.array(mfcc_hyp)
    if ref.size == 0 or hyp.size == 0:
        return float('inf')
    # Use dtw-python with euclidean distance method
    alignment = dtw(ref, hyp, dist_method='euclidean', distance_only=True)
    # Get normalized distance (preferred) or compute from distance
    if hasattr(alignment, 'normalizedDistance') and alignment.normalizedDistance is not None:
        normalized = alignment.normalizedDistance
    else:
        # Fallback: normalize by path length
        path_length = max(1, len(alignment.index1))
        normalized = alignment.distance / path_length
    return float(normalized)

def dtw_similarity_score(normalized_distance, scale=1.0):
    if not np.isfinite(normalized_distance):
        return 0.0
    k = 10.0 * scale
    score = math.exp(-k * normalized_distance)
    return float(score)

