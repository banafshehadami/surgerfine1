"""Original decode function from original_tcn_eval_viterbi.py."""
import numpy as np

def decode(logp, initial, transition, weight):
    if weight == 0:
        return logp.argmax(axis=1)
    score = logp[0] + weight * np.log(initial)
    link = weight * np.log(transition)
    ptr = np.empty(logp.shape, np.uint8)
    classes = np.arange(logp.shape[1])
    for t in range(1, len(logp)):
        step = score[:, None] + link
        ptr[t] = step.argmax(axis=0)
        score = step[ptr[t], classes] + logp[t]
    pred = np.empty(len(logp), dtype=np.int64)
    pred[-1] = score.argmax()
    for t in range(len(pred)-1, 0, -1):
        pred[t-1] = ptr[t, pred[t]]
    return pred
