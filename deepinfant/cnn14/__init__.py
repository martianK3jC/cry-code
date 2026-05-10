"""
PhilCry — this folder (cnn14) is the “classroom” for the cry classifier on a computer.

What this file does
-------------------
Turns ``cnn14`` into a Python package and gives a one-screen map of the training / evaluation /
export scripts in this directory (read the other ``.py`` files for detail).

In plain terms:
  • Scripts here turn raw sound files into numbers the model can learn from.
  • They train a neural network in three stages (head only → more layers → Filipino tuning).
  • They measure accuracy and export a compact file (ONNX) that runs on the Raspberry Pi.

Open individual .py files — each one is documented for readers who are not programmers.
"""
