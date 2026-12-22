"""Explicit averaging conventions, independent of training code."""
import math


def classification_metrics(truth, pred):
    if not truth or len(truth) != len(pred):
        raise ValueError('Nonempty aligned predictions required')
    recall, f1 = [], []
    for c in range(3):
        tp = sum(y == c and p == c for y, p in zip(truth, pred))
        fp = sum(y != c and p == c for y, p in zip(truth, pred))
        fn = sum(y == c and p != c for y, p in zip(truth, pred))
        recall.append(tp/(tp+fn) if tp+fn else 0.)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return {'accuracy': sum(y==p for y,p in zip(truth,pred))/len(truth),
            'recall_macro': sum(recall)/3, 'f1_macro': sum(f1)/3}


def regression_metrics(truth, pred):
    if not truth or len(truth) != len(pred):
        raise ValueError('Nonempty aligned predictions required')
    if not all(math.isfinite(float(v)) for v in list(truth)+list(pred)):
        raise ValueError('Non-finite prediction')
    errors = [float(p)-float(y) for y,p in zip(truth,pred)]
    mean = sum(truth)/len(truth)
    sst = sum((y-mean)**2 for y in truth)
    return {'rmse': math.sqrt(sum(e*e for e in errors)/len(errors)),
        'r2': 1-sum(e*e for e in errors)/sst if sst else None,
        'tacc_10': sum(abs(e)<=10 for e in errors)/len(errors),
        'tacc_20': sum(abs(e)<=20 for e in errors)/len(errors)}
