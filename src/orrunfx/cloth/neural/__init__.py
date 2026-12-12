# SPDX-License-Identifier: GPL-3.0-or-later
"""Orrun Drape: our own small neural network that previews how a garment hangs, in a blink.

It is trained only on drapes that our own ZOZO simulations made (``data``), so there is no outside
model and no licence to track. Training uses PyTorch (``train``, the ``train`` extra, run on the 4090
or a pod); the trained network is a few MB of plain arrays that ``model`` runs with numpy alone, so
the app ships without PyTorch. ZOZO still makes the final cloth; the network is the instant preview.

    graph     a garment as a graph: vertices, mesh, bend and seam edges, materials; the body as points
    features  what the network sees at each vertex and edge (shared by training and the app)
    model     the network in numpy, the step-by-step drape, and a quick clean-up pass
    data      random garments simulated with our cloth engine and saved as training samples
    train     PyTorch training, exported to the numpy weights file
    cli       ``orrunfx-drape gen | train | eval | info``

See docs/NEURAL_CLOTH.md.
"""
