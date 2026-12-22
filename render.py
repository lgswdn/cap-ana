"""Render a bundled CaP program using showcase/render.toml."""

import argparse
import tempfile
import tomllib
from pathlib import Path

from cap_ana.robot import Franka7DOF, RoboPanoptes9DOF
from demos.blender import film
from demos.policy import Policy


def main():
    root = Path(__file__).resolve().parent
    showcase = root / "showcase"
    config = tomllib.loads((showcase / "render.toml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=config)
    case = parser.parse_args().demo
    settings = config[case]
    demo = Policy(showcase / f"{case}.cap", root / "renders" / settings.get("output", case),
                  settings["reference"], settings["orange"])
    if settings.get("scene") == "conveyor":
        from demos.parcel import Modular, Panda, render
        robots = (("franka", Panda()), ("robopanoptes", Modular()))
    else:
        robots, render = (("franka", Franka7DOF()), ("robopanoptes", RoboPanoptes9DOF())), Policy.render
    demo.dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder)
        for name, arm in robots:
            frame_count = render(demo, cache, name, arm)
        film(demo, cache, frame_count)


if __name__ == "__main__":
    main()
