import math
class CosineUp(object):
    def __init__(self,num_loops):
        self._num_loops = num_loops

    def get_value(self, epoch):
        if epoch > self._num_loops:
            return 1
        value = math.cos(((epoch/ self._num_loops)-1)* math.pi )+1
        return 0.5*value

class LogUp(object):
    def __init__(self,num_loops):
        self._num_loops = num_loops

    def get_value(self, epoch):
        if epoch > self._num_loops:
            return 1
        value = math.cos((0.5*(epoch/ self._num_loops)-0.5)* math.pi )
        return value

class ExpUp(object):
    def __init__(self,num_loops):
        self._num_loops = num_loops

    def get_value(self, epoch):
        if epoch > self._num_loops:
            return 1
        value = math.cos((0.5*(epoch/ self._num_loops)-1)* math.pi )+1
        return value

class LinearUp(object):
    def __init__(self,num_loops):
        self._num_loops = num_loops

    def get_value(self, epoch):
        if epoch > self._num_loops:
            return 1
        value = epoch/ self._num_loops
        return value


def counterfactual_delta(epoch, start_epoch=10, beta=0.9, delta_max=0.5, ramp_epochs=20):
    """Zero before start; exponential expansion, then a continuous plateau.

    ramp_epochs=0 keeps the asymptotic schedule for the entire training run.
    """
    if start_epoch < 10:
        raise ValueError("cf start must follow the original 10-epoch p warm-up")
    if not 0.0 <= beta < 1.0:
        raise ValueError("cf beta must be in [0,1)")
    if not 0.0 < delta_max <= 1.0:
        raise ValueError("cf delta_max must be in (0,1]")
    if ramp_epochs < 0:
        raise ValueError("cf ramp epochs must be non-negative")
    if epoch < start_epoch:
        return 0.0
    t = epoch - start_epoch + 1
    if ramp_epochs:
        t = min(t, ramp_epochs)
    return delta_max * (1.0 - beta ** t)
