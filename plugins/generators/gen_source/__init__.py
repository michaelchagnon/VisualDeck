# SPDX-License-Identifier: MPL-2.0
"""The Generators plugin: VisualDeck's own generators (src/generators.py: color,
gradient, noise, live text) as the live source gen://. Insert › Add Generator…
makes them (Find Devices does not list them: they are not devices)."""
import generators


def register(api):
    api.add_source(generators.SCHEME, generators.Generator, label="Generator",
                   help="gen://<color|gradient|noise|text>?<settings>&w=<width>&h=<height> "
                        "(Insert › Add Generator… writes it)")
