"""Why the airplane is as it is: the problem that was solved, the price of each limit, and a card for each decision (explorer/review/decisions.js)."""

# {group: {id: title}}: the cards, in the page's order. Each is at `why-<id>` on the tab `design`
CARDS = {
    "Concept and power": {
        "motor": "A motor, no hand launch",
        "motor-choice": "Motor",
        "propeller": "Propeller",
        "battery": "Cell",
        "brick": "Receiver, speed controller and servos in one",
        "motor-tilt": "Motor tilt",
    },
    "Wing shape": {
        "span": "Span",
        "chord": "Area and chords",
        "concave-chord": "Concave chord",
        "sweep": "Sweep",
        "rib-bays": "Rib bays",
        "washout": "Washout",
        "dihedral": "Dihedral",
        "airfoils": "Airfoils",
    },
    "Wing structure": {
        "open-bottom": "Open bottom",
        "dbox": "D-box",
        "spar": "Spar",
        "spar-position": "Spar position",
        "ribs": "Ribs",
        "trailing-edge": "Trailing edge",
        "film": "Film",
        "brace": "Root joint",
        "wing-mount": "Wing mount",
    },
    "Tail and controls": {
        "vtail": "V-tail",
        "vtail-angle": "V-tail angle",
        "tail-arm": "Tail arm and volumes",
        "boom": "Boom",
        "vtail-shape": "Tail area and aspect ratio",
        "vtail-panels": "Tail panels",
        "hinge": "Hinge line",
        "throws": "Throws",
        "tail-incidence": "Tail incidence",
        "pushrods": "Pushrods",
    },
    "Balance, handling, loads": {
        "cg": "Balance point",
        "handling": "Handling limits",
        "turn": "Design turn",
        "load-factor": "Limit load",
        "dive-speed": "Dive speed",
        "glue": "Glue and growth",
        "jig": "Jig",
    },
}


def data(params: dict, perf: dict, page: dict, saved: dict | None) -> dict:
    return dict(cards={group: {k: dict(title=title) for k, title in cards.items()} for group, cards in CARDS.items()})
