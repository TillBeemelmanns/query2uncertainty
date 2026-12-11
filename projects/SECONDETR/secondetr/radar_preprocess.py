import torch

from mmcv.transforms.base import BaseTransform
from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class DecomposeVelocity(BaseTransform):
    """Decompose Velocity to x and y components.

    Args:
        dim (int): The dimension of the velcity. Default: 5.
    """

    def __init__(self, dim=5) -> None:
        self.dim = dim

    def transform(self, input_dict: dict) -> dict:
        """Call function to decompose velocity into x and y components.
        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the updated point clouds data.
            Updated key and value are described below.

                - points (:obj:`BasePoints`): Veloctiy Decomposition
        """
        points = input_dict['points']

        x = points.tensor[:, 0:1]
        y = points.tensor[:, 1:2]
        velocity = points.tensor[:, self.dim:self.dim+1]
        
        v_x = torch.cos(torch.atan2(y, x)) * velocity
        v_y = torch.sin(torch.atan2(y, x)) * velocity

        points.tensor = torch.cat([points.tensor, v_x, v_y], dim=1)
        points.points_dim = points.points_dim + 2
        
        input_dict['points'] = points
        return input_dict

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(dim={self.dim})'
        return repr_str
    
    
@TRANSFORMS.register_module()
class NormalizePointCloud(BaseTransform):
    """Nommalize Point Clouds.

    Args:
        mean (list): The mean value for normalization.
        std (list): The std value for normalization.
    """

    def __init__(self, mean, std) -> None:
        self.mean = torch.Tensor(mean)
        self.std = torch.Tensor(std)

    def transform(self, input_dict: dict) -> dict:
        """Call function to decompose velocity into x and y components.
        Args:
            results (dict): Result dict containing point clouds data.

        Returns:
            dict: The result dict containing the updated point clouds data.
            Updated key and value are described below.

                - points (:obj:`BasePoints`): Veloctiy Decomposition
        """
        points = input_dict['points']
        points.tensor = (points.tensor - self.mean) / self.std
        input_dict['points'] = points
        return input_dict

    def __repr__(self) -> str:
        """str: Return a string that describes the module."""
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std})'
        return repr_str