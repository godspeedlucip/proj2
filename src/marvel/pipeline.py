from torch import nn
from .models.mpnet import MPNet, build_network_input
from .motion.integration import integrate_svf
from .reconstruction.warp_sum import reconstruct


class MarvelPipeline(nn.Module):
    def __init__(self, model: MPNet, integration_steps: int, intensity_scale: float, chunk_size=None):
        super().__init__()
        self.model, self.integration_steps = model, integration_steps
        self.intensity_scale, self.chunk_size = intensity_scale, chunk_size

    def forward(self, batch):
        velocity = self.model(build_network_input(batch.spar, batch.fdk, self.intensity_scale))
        displacement = integrate_svf(velocity, self.integration_steps)
        prediction = reconstruct(batch.spar, displacement, chunk_size=self.chunk_size)
        return {'velocity': velocity, 'displacement': displacement, 'prediction': prediction}
