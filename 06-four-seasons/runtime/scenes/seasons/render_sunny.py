"""Choose the model source excerpt displayed in the master."""

from .render import Renderer
from .revised_autumn import leaf_fall
from .spring_bloom import SpringBlossoms
from .winter_view import WinterView
from .year_events import _rowing_path


def seasonal_panels():
    excerpts = {
        "summer": (_rowing_path, "thrust", "thrust ="),
        "autumn": (leaf_fall, "wait.append", "if world.camera"),
        "winter": (WinterView.freeze, "thickness =", None),
        "spring": (SpringBlossoms.mesh, "opens =", "progress ="),
    }
    panels = {
        season: Renderer.code_card(source, highlight, rows=18, title=season.upper(), first_line=first)
        for season, (source, highlight, first) in excerpts.items()
    }
    return lambda state: panels[state.season]
