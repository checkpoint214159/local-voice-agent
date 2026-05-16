# Ben's Local Voice Agent Repo.

Hello me is ben. Me want local voice agent, but online so many guides to create one too easily.
I want to work slightly lower level (not completely from scratch of course)


## Ground rules:

While I do want a performant system, I don't want to simply reuse other people's libraries wholesale, thats just not very interesting. Instead use some that I don't feel much learning from, then for the parts that I genuinely want to know how they work, write my own code with minimal (nonzero) AI help.

For instance, Cactus itself can probably nearly do an extremely basic setup of "recording my voice and doing something fun with it". However, this lacks configurable manual input (how can I configure it to run based on press, or better yet listen passively until its time comes) and control over the output. Yes I can simply wrap it further, but at that point it just feels like a Hackathon, not a project that I can learn from.

So to clearly define what I can claude code / use agents for:
1. If it genuinely teaches me nothing, and is more so just moving some code around
2. To do some signficant amount of broad planning, e.g using grill-me for coming up with more descript plans
3. IF it involves some kind of harness or skills that I create myself, and am using this as a testing grounds for it.


## Initial planned structure of Voice Agent system:

use pynput (or some other input based python lib) + sounddevice (pyhton wrapper around PortAudio) for inputs
Use mlx-whisper to parse speech to text
Use Cactus Compute Engine (see if I use the Python sdk) to parse it
Output to obsidian MCP
Pocket TTS back to speech.

This is probably still a very 'wrapper' approach, which is fine as long as we initially make it work:
- to further extend it, see if mac has any built in support for voice activation (how does their Hey Siri stuff work) (apparently they dont)
- fine tune to especially recognize my voice maybe? or somehow filter for noisy background TV things
- 