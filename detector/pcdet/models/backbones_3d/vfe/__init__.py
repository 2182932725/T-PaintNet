# from .mean_vfe import MeanVFE
# from .pillar_vfe import PillarVFE
# from .vfe_template import VFETemplate

# __all__ = {
#     'VFETemplate': VFETemplate,
#     'MeanVFE': MeanVFE,
#     'PillarVFE': PillarVFE
# }


from .mean_vfe import MeanVFE
from .pillar_vfe_attn import PillarVFE
from .vfe_template import VFETemplate

__all__ = {
    'VFETemplate': VFETemplate,
    'MeanVFE': MeanVFE,
    'PillarVFE': PillarVFE
}
