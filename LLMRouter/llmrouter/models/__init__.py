"""Public router and trainer exports used by the CLI modules."""

from .automix import AutomixRouter, AutomixRouterTrainer
from .causallm_router import CausalLMRouter, CausalLMTrainer
from .elorouter import EloRouter, EloRouterTrainer
from .gmtrouter import GMTRouter, GMTRouterTrainer
from .graphrouter import GraphRouter, GraphTrainer
from .hybrid_llm import HybridLLMRouter, HybridLLMTrainer
from .knnrouter import KNNRouter, KNNRouterTrainer
from .largest_llm import LargestLLM
from .mfrouter import MFRouter, MFRouterTrainer
from .mlprouter import MLPRouter, MLPTrainer
from .personalizedrouter import PersonalizedRouter, PersonalizedRouterTrainer
from .racerrouter import RACERRouter, RACERTrainer
from .routerdc import DCTrainer, DCRouter
from .smallest_llm import SmallestLLM
from .svmrouter import SVMRouter, SVMRouterTrainer

try:
    from .gnosis_latent_router.router import GnosisLatentRouter
    from .gnosis_latent_router.trainer import GnosisLatentRouterTrainer
except ImportError:
    GnosisLatentRouter = None
    GnosisLatentRouterTrainer = None

try:
    from .router_r1 import RouterR1
except ImportError:
    RouterR1 = None

__all__ = [
    "AutomixRouter", "AutomixRouterTrainer", "CausalLMRouter", "CausalLMTrainer",
    "DCRouter", "DCTrainer", "EloRouter", "EloRouterTrainer", "GMTRouter",
    "GMTRouterTrainer", "GnosisLatentRouter", "GnosisLatentRouterTrainer",
    "GraphRouter", "GraphTrainer", "HybridLLMRouter", "HybridLLMTrainer",
    "KNNRouter", "KNNRouterTrainer", "LargestLLM", "MFRouter", "MFRouterTrainer",
    "MLPRouter", "MLPTrainer", "PersonalizedRouter", "PersonalizedRouterTrainer",
    "RACERRouter", "RACERTrainer", "RouterR1", "SmallestLLM", "SVMRouter",
    "SVMRouterTrainer",
]
