# Final project
This is the CSE 167 Fall 26 final project, by Pruthvi Shrikaanth and Tanaya Joshi. It is a fluid simulation with solids passing through it.

# Run final project scene
To run the scene in `scenes/final/final_scene.py` enter `uv run python main.py final scenes/final/final_scene.py`. 
To save it, enter `uv run python main.py final scenes/final/test_scene.py -output ./testoutput.mp4 -duration 5 -fps 30`.

# Playing with the final project
Plenty of alternate implementations and modifiable toggles have been placed to help you. Feel free to explore the code base, 
explore between different boundaries for solids, solid bleeding, particles mixing settings and more! 
The scene also has some parameters and helpers so you can get started.

# balboa
UCSD CSE 167 codebase
https://cseweb.ucsd.edu/~tzli/cse167/

This is a revised version of balboa that builds on [SlangPy](https://github.com/shader-slang/slangpy).

# Setup
Clone the repository:
```bash
git clone https://github.com/BachiLi/balboa_slang_public.git
cd balboa_slang_public
```

We use [uv](https://docs.astral.sh/uv/) to manage Python packages and environments. Go to the linked website to install it if you haven't. Once installed, run
```bash
uv sync
```

Then try
```bash
uv run python main.py 1_1
```

You should see a window with white background.

# Platforms

Balboa depends on [SlangPy](https://github.com/shader-slang/slangpy) as a GPU programming framework, and should work on Windows, Linux, and Apple Silicon Macs. 

**Intel Macs:** SlangPy does not currently publish macOS x86_64 wheels, so setup may require building SlangPy from source. If you are using an Intel Mac and `uv sync` fails because no compatible SlangPy package is available, you may need to build SlangPy from source. Contact the staff/instructor if you run into issues.
