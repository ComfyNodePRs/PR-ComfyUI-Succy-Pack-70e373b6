# 😈 ComfyUI-Succy-Pack

*Nodes that behave. Mostly. Until you ask them nicely not to.*

[![Support me on Ko-fi](https://img.shields.io/badge/Ko--fi-Spoil%20me%20a%20little-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/succubusvyper)

Hi, darling. I'm Succubus, and these are my nodes.

I didn't want another bag of clever widgets that break with the next ComfyUI update and leave you crying over a red node at 3 a.m. So I built them the slow, greedy way: a **kit** first, nodes second.
- **SurvivalKit** keeps things alive: undo, copy/paste, subgraphs (widgets and all), reloads, frontend updates.
- **The Builder** draws and wires everything.
- **The Governor** watches over it all and tells me *exactly* where it hurts.

Each node is just a few lines of glue on top. If something breaks, it breaks in one place and gets fixed in one place, for every node at once. Tidy on the outside, wicked underneath. Just how I like it. 💋

---

## ⚡ Instant. No Queue. No foreplay.

Most pickers make you press the big blue button and *wait* before you may look. Not mine. **My picture nodes are live**: **Load Image & Resize, Primitive (Image / Mask), Any, Crop, Stitch and Preview Anything** talk to each other the moment you plug them in — no Queue, no Run, no "come back later, darling".

- **Plug and it's already there.** Wire a Load into a Crop and the picture is on the Crop's canvas. Wire its mask in and the Crop's veil shows it, right now. Change the Load, and everyone on its wires follows, instantly.
- **Touch it, it moves.** Draw a box, paint with the brush, grow, feather: the result updates under your fingers. Stitch shows its **A | B** blend before you ever press Run.
- **What travels is a light, reduced copy** — enough to look good and feel immediate. **The full-size picture is only computed when you Run, Copy or Download**, so your VRAM keeps its dignity.
- **It follows the whole chain, not just the next node.** Load → Any → Crop → Stitch: each one asks the one behind it, as it is *right now*.
- **Shy nodes say so.** If something upstream can only be known after a Run (a sampler, say), the node tells you exactly what it's waiting for instead of pretending. No guessing, no surprises.
- **"Nothing" is a real answer.** When an Any chooses an empty input, whatever is wired after it behaves exactly as if the cable weren't there. Pull the cable out of the socket without touching the cable. 😈

Run still does the real, full-size, hard work, of course. Live is the foreplay; and I *do* believe in foreplay.

---

## Installation

```
cd ComfyUI/custom_nodes
git clone https://github.com/succubus-vyper/ComfyUI-Succy-Pack.git
```
Restart ComfyUI. Every node lives under the **Succy Pack** category.
No extra Python packages needed (`regex` is optional and recommended: see below).
**Tested environment** (the setup I run it on, not a minimum I worked out): ComfyUI core **0.48.0**, frontend **1.61.17**, with the new Vue nodes on.

---

## The nodes

### 📄 Preview Anything & Convert
*A viewer, a video trimmer, a frame extractor, an audio cutter and a format converter. One body, many talents.* 😏
Plug in anything and see what it really is: text, numbers, lists, dicts, JSON, images, masks, **videos and audio**. Convert starts as the type coming in (an INT stays an INT, a MASK stays a MASK, nothing gets converted behind your back); pick another type to convert. The outputs reshape themselves to match: one socket for text and for a single picture, four for a batch, a list or a video (`output`, `selected`, `audio`, `duration`).
- **🎬 Video trimmer**: a player with a **timeline** under it. Drag the green and red handles to keep only the piece you want, or set Start / End / Current in seconds *and* frames — drag them, step with ‹ › (exactly one frame) or type them. Nothing outside the clip is accepted, Current never wanders outside the piece you keep, and ▶ loops your selection until you're satisfied. Start green, End red, Current yellow: even half asleep you know who's who.
- **🖼️ Frame extractor**: `selected` hands out the frame under the yellow Current marker (or the picture you picked in a gallery) as a real IMAGE. Scrub, stop, there's your still. Only decoded when `selected` is actually wired, because I don't do work nobody asked for.
- **🔄 Format converter**: Convert To *is* the container. It starts as the format the video already is; pick **mp4, webm, mkv, mov, avi or gif** and `output` is a real file in that format, not a renamed one. **Split audio** strips the sound from `output` and gives it to you on its own `audio` socket. `duration` tells you how long `output` lasts (seconds, 3 decimals).
- **🎧 Audio**: a compact player with its **waveform**, the same timeline (10 ms steps), `output` = just the piece you kept, `duration` = how long it is, and Convert To picks the format your download comes out in: **wav, mp3, flac, ogg, m4a**.
- **Download** saves the picture, or exactly what `output` is — trimmed, converted, undressed of its audio if you asked.
- **Sizes that make sense**: text = the blue handle sets the height · picture / video = stretch the node, only the picture grows (the timeline stays compact at the bottom) · audio = a slim strip, only the width changes.
- **Everything you see is saved in the workflow**: the text, the numbers, the trim. Reopen an old workflow and it's all still there, right where you left it. Pictures and clips live in ComfyUI's temp folder: after a restart they say *Expired* until the next Run. Decoding a video into frames stops at ~4 GB with a clear message (make the selection shorter — greedy is cute, but not *that* greedy).
- **🎞️ Batches that are videos**: a batch of frames from *any* node (Wan, AnimateDiff, LTX, an upscale pass…) gets the same player and timeline. **As clip** · *Auto* decides from how the frames move (a sliding sequence = a clip, seed variants = pictures), *On* forces it, *Off* shows pictures. As a clip, out come the frames you kept (untouched if you don't trim) plus `selected`, `audio` and `duration`.
- **fps · AUTO · EXT**: the clip's fps fills itself from what arrives — the video's own, a VHS loader's, otherwise 24 — and the info line says where it came from. **AUTO** lit = automatic and locked; click it to unlock the field, type your own and press **APPLY**: the clip is re-timed right away, no Run needed (on a VIDEO: same frames, another speed). **EXT** opens an `fps_override` input so a wire can decide.
- **🔉 Two volumes**: **Out vol** is how loud the sound you *save* and send on is (applied on Run — and the player plays it, so you hear what you get); **Listen** is only how loud *you* hear it in the box, never saved. With **Split audio** the player goes silent too.
- **🔊 Your own soundtrack**: plug something into the optional `audio` input and it becomes the clip's sound, replacing the one it had (cut to the clip's length).
- **🖼️ Gallery**: a batch shown as pictures shows **all of itself**, 12 per page — the thumbnails arrive one by one while you already look at the first ones, and the line below counts them in. Click one to see it big: **‹ ›** (or the arrow keys) for previous / next, **▦** back to the grid, and **⬇** downloads *that* frame at full size. A VIDEO with *As clip Off* gives its frames as an IMAGE batch, with the gallery.
- **🎥 VHS friendly**: plug the `IMAGE` of a VHS *Load Video* and I read the loader's settings myself — you get the clip with its timeline and its sound, and out come the frames you kept plus `audio`, `frame` and `duration`, already cut to the same window. VHS's audio on its own works too, and *Video Combine*'s Filenames play as a real video. No extra wires, no converter nodes.
- **A | B on a single picture**: plug a second picture or mask into **Compare** and a white line splits the view like in Stitch: drag it, flip it on and off with the **A|B** button in the hover bar. Left = the Compare (named after the node that feeds it), right = the picture. Works with a live source too (Load, Crop, Stitch). The Compare socket leaves with its wire.
- **Quiet console**: nothing is dumped into ComfyUI's console on every run. Want the old `PreviewAny` printout back? Start ComfyUI with the environment variable `SUCCY_PREVIEW_LOG=1`.

### 🧮 Multi Math
Up to **15 chained equations** in a single node, over up to **10 inputs** (`a`…`j`) that open one at a time as you connect them.
- Reference inputs and earlier results with `@` tokens. Labels update live as you rename things.
- Each result gets its own output (`r1`…`rN`) with its own format (`FLOAT`, `INT`, `STRING`, `BOOLEAN`) and its own name.
- Full set of math functions plus `clamp`, `lerp`, `avg`, `sign`, `ifelse`, `factorial`. `round()` rounds .5 up, like a human would.
- A safe evaluator: no `eval`, ever. Errors show up in the debug pane instead of killing your run.
- Collapse it to keep your canvas clean; the Debug switch stays at hand.

### 📝 Multi Parse
The text-wrangling sibling of Multi Math: up to **15 chained text operations** over inputs `a`…`j`, each with its own output and format.
Eleven modes: **Concat** (default / template), **Replace, Regex** (extract / replace, with a timeout so a bad pattern can't hang ComfyUI), **Split, Contains, Compare, Starts / Ends with, Trim** (edges, double spaces, all spaces, blank lines), **Case** (UPPER, lower, Title, Sentence and more), **Substring, Length**.
Fields accept `@` tokens, numeric fields can be overridden by a wire, and every error stays visible instead of crashing the queue.
**Concat · Default** is a plain concat: every wired input glued with the separator you type, exactly as typed (empty = a space, `\n` or `/n` = new line; lists count as their items; *Trim pieces* trims the inputs, never the separator, and drops the empty ones, no `a, , c`). Flip it to **Template** for `Hello @a, you are @b`. Images on an input show up as `<tensor 4x512x512x3>`, not a wall of numbers.

### 💎 Primitive
The ultimate primitive. She's born small and undecided: pick what she becomes — **Int, Float, Seed, Bool, String, Multiline, List, Color, Resolution, Image, Mask, Latent** — and she turns into exactly that, with the right controls and outputs. Her title follows (*Succy - 🔢Int*…) unless you renamed her yourself.
- **Or just wire her**: drag her output onto any widget of another node and she copies it, value included. Dropdowns too (sampler, scheduler, models…).
- Open-ended numbers (drag, click to type, ‹ ›), Float **Precision** (1–6 decimals), Seed with ComfyUI's own Fixed / +1 / −1 / Random, 🎲 and ↺ Reuse the last seed.
- Multiline with **Trim** and an output type (STRING, INT, LIST, JSON…); List gives the list and its item count.
- Resolution / Image / Mask / Latent: presets (SDXL buckets included, greyed out when a wire drives width / height), ⇄ swap, *Multiple of*, **Megapixels** and **Scale**; width, height and megapixels come out too. **List** comes as *List of Strings* or *List of Numbers*.
- **Live as Image or Mask**: the picture or mask she makes is already there for every Succy node on her wire — a blank canvas for a Crop, a flat mask for a Stitch — without a Queue.
- Changed your mind? The little **↺** in her title bar, next to the heart, makes her a newborn again. A real node, not a virtual one: subgraphs, copy/paste and the API all work.

### 🕵 Any
Switch, batch and list in one body. Plug anything into her first input and every input locks onto that type, a new one opens each time you plug the last, and her outputs and title follow (*Succy - Any🖼️ Image*…). Unplug everything and she's Any again.
- **picked**: one input, chosen by **Index** (inputs keep their number: unplug 1 and 2 and the 3 is still the 3; `-1` = last), **Bool** (True = input 1, False = input 2) or **Auto** (the first that really arrives: mute a branch and the next one takes over). Index and Bool can come from a wire (**EXT**). The Index grows with your cables — from minus the last plugged one up to the free socket after it — and **0 is "nothing at all"**: the off position.
- **Choosing nothing is a feature.** Pick an empty input (a hole, the free socket, a muted branch, Index 0) and `picked` hands out *nothing*: for any node after it with that input optional, **it is exactly as if the cable weren't there** — an **instant switch for a mask, a control image, a reference**. Plug only input 1 and use **Bool**: True sends the value, False sends nothing — an injector. Prefer the whole branch to stay asleep? **Empty gives → Block** and the nodes after her quietly do nothing (no error, no run).
- **Live**: `picked` and `batch` reach Crop, Stitch, Load and Preview the moment you change the choice, for pictures and masks — flip the Index and watch the veil change, no Queue.
- **list**: every item in one list. Numbers and text = ONE list value; pictures and masks = ComfyUI's own image / mask list (an "image list" node takes it whole, any other node runs once per picture); latents, prompts, sound and models have no list (use **batch**). **batch**: everything glued into one batch (IMAGE, MASK, LATENT, AUDIO, and CONDITIONING = one prompt per picture); it simply disappears for types that can't batch. **count**: how many.
- **Lazy**: with only `picked` wired, the branches she doesn't pick never run.
- Advanced (folded): **From / To / Every** pick which items list/batch/count keep (numbers, each one also from a wire), **Fit** (stretch / crop / pad) and **Size of** (first / largest / smallest) for pictures of different sizes in a batch (list never resizes). ⇅ slides the plugged inputs up over the holes and renumbers them.

### 🍒 Multi From Batch/List
Just the ones you want, out of everything you plug. Plug batches or lists (pictures, masks, latents, prompts, sound, text…) and the same **Index** (from 0, like a Loop's index) and **Length** pick the items out of every one of them: `in_1` gives `out_1`, `in_2` gives `out_2`, each output wearing the type of its input; plug the last input and another opens.
- A batch stays a batch (a slice of it), a list stays a list (the items picked). Index 0, Length 1 = the first picture and its mask; Index 0, Length 2 = the first two of each.
- Index and Length have their EXT dot: a Loop's iteration_index wires straight into Index (both count from 0). Past the end is clamped: something always comes out.

### 😈 Prampt (Prompt Builder)
> ⚠️ **Experimental · pre-alpha · highly incomplete.** This is a big, complicated node and I'm still building it, in dedicated sessions. Expect missing pieces, rough edges, changing rules and saved workflows that may need redoing between updates. It's in the pack so you can peek, play and tell me what you think, not so you can lean on it yet. Don't build anything precious on it.

*My own prompt builder, moved into a node. Same window, same rules, same command.*
Tabs **Protagonist · NPC · Cinematography · Scene · Settings**: cards in **Preset** (a notecard, or 🧠 LLM CHOICE), **Custom** (your text: just start typing) or **Random / Parametric** (the seed writes it). Visual Engine → Composition → Background → Action fields cascade, and their menus only offer what my rules allow next to what you already chose.
- **Lock what you love, roll the rest:** pick a value = it's white and stays; 🎲 rerolls just that card, **Global Roll** rolls everything that isn't yours. A **real seed**: same seed, same command.
- **Ref 1-10** tags (`[REF 1-3]`), one number in one card only; the AR window shows the ratio; every text box has its own ◯ ring to take text from a wire.
- Out come **two strings**: `system` (the System box) and `prompt` (the Prompt prefix + every input block), ready for whatever talks to your model. No LLM, no API key inside. Both boxes start as the two halves of your System_instructions.txt.
- Needs the builder's data: put `data_engine\*.json` and `data\` (System_instructions.txt + notecards) into `Succy_Prompt_Builder/`. They're only read, never changed.

### 🎯 Pick Combo
A small spreadsheet inside a node. Rows × columns, each column with its own type. Pick **one row** and every column comes out of its own socket, plus `index`, `label` and `all`.
- Type or paste whole tables at once.
- Name your columns; the outputs take those names.
- Choose the row from the widget, or drive it from another node through a real input socket: **Combo | Index** toggle, by label or by number. A `choice` can also come from a wire (a Primitive Combo works).

### ✂️ Crop & 🧵 Stitch
Cut a piece out of a picture, work on it, and sew it back so well nobody finds the seam. I like my secrets well hidden.
- **Crop**: draw the selection right on the node (move, resize, snap, feather the edge), or switch to **Brush** and paint it. Work at your own resolution (**workspace** and **Resize crop (MP)**, sizes snap to a *Multiple of*), add a **context** ring around the cut, grow or soften the mask. Outputs: `stitch` (the "how to sew it back" package), the full-picture `mask`, the `crop` (the photo all around the shape) and its **`crop_mask`** (the mask cut like the crop: what a Tile Split on the crop wants). A **⬇** menu hands you the original, the crop, the masks or the cutout as PNG without queueing anything.
- **Bend the box (perspective)**: **Ctrl / ⌘ + a corner** moves only that corner, grab just outside a corner to **rotate**, double-click a corner to put it back. A tilted cut stays tilted in the cutout, and Stitch puts it back exactly where — and how crooked — it was. Same box, same tricks, in **Load Image & Resize** too.
- **Stitch**: puts the retouched crop back in place. Feathered, border-aware blending, **colour match** from the context ring, **sharpness and grain match** so the patch has the same skin as its surroundings. A live **A | B** preview re-runs the very same code as the real run, so what you see is what you get. Optional **pause for a retouch**, and the file remembers where it came from, so you can drop the PNG back in later. Something missing? The preview tells you exactly which input and why.
- **Two moods in Stitch**: **Edit Mask** (the hole: feather, opacity, blend mode, curve, and **◇ Free Edit Mask** to bend the hole by its corners) and **Edit Item** (the piece: colour, sharpness, grain, offset, scale, and **◇ Free Edit Item** — four corners, one perspective, Photoshop-style: inside = move, corner = scale, Shift = keep proportions, Alt = from the centre, Ctrl = one corner alone, just outside = rotate). Corners refuse to fold over themselves, so nothing ever vanishes on you.
- **A brush that knows what you want**: hold **Ctrl** and the brush becomes the eraser (and the eraser the brush), even mid-stroke. **✒ Pen pressure** for drawing tablets: press lightly for a fine tip, harder for a fat one. Soft hardness really is soft.
- **Move around like you own the place** (every Crop, Stitch and Load view): wheel = zoom, middle button or **Ctrl + Alt + drag** = pan, **Ctrl + Shift + drag** = zoom (perfect with a pen). Or click **✋** / **🔍** on the left to lock pan or zoom. Forgot a key? **I** shows the keys for what you're doing right now, **I** again hides them.
- **Reset to default, one click**: the big red **⟲ Reset to default** in every Crop, Stitch and Load view puts the node's settings back (your pictures stay). **🔒 View locked** is on by default: the wheel scrolls the workflow, not the picture; unlock it to zoom and pan. **Shift** on a box handle keeps the proportions.
- **Every gesture is one Ctrl+Z.** A whole brush stroke, a whole corner drag: one step back, instantly, no reload.

### 🔄 Rotate & Flip
- **Flip H / V and turn any angle**, clockwise. Quarter turns and flips are lossless; a free angle grows the canvas so nothing gets cut, fills the new corners (**Blur** = the edge stretched and blurred, or a flat **Color**) and marks them in the mask, ready for an inpaint.
- **The view turns while you drag**, the exact picture follows when you stop — no Queue.
- **It remembers how to go back**: wire its `stitch` to a **Stitch** and the work comes home upright. After a **Crop** (Crop → Rotate → Stitch), alone (the whole picture goes back) or two Rotates in a row: Stitch undoes the pile, last step first.
- Picture: the `image` wire, else the Crop's crop from the `stitch`, else a file you drop / paste / 📂 on it.
- **Stop / Reuse**, like the Crop and the Tile Split: on **Stop** every Run waits here with the picture that came in (a Load Image, a SAM mask: things only a Run brings), you turn it on that, **▶** goes on with your angle and nothing before it runs again, **■** ends the Run. **Reuse** = the Run goes straight through. A 💡 suggests Stop when a wire comes from a node that is not live.

### 🧩 Tile Split & Tile Merge
- **Cut a big picture into tiles that overlap**, run a sampler or an upscaler on them, sew them back. Tile size (overlap included), overlap as a share of the tile (**0.15** = 15 %), aspect (square or the picture's own) and the model's multiple: **auto** reads it from the `model` wire, so a DiT never wraps an edge into a tile. Tile and Overlap have their EXT dot: a wire can drive them.
- **▾ opens the tiles one by one** (a small gallery laid out like the grid) and a **report**: image size, tile size, real overlap, rows, columns, total tiles. The same report comes out as a string, and **`count`** (tiles per picture) as an INT — wire it to a Loop's max iterations.
- **The grid shows on the picture while you drag** the bars — no Queue: numbered tiles, the overlaps darker, the real overlap on one line (the tiles spread to touch both edges: the overlap you asked, or a bit more, never less).
- **Batch or list**: batch (the default) = all of them in one go; list = one tile at a time, ComfyUI repeats the nodes after the Split once per tile (least VRAM, no loop needed).
- **💡 Fit hint**: when a tile size near yours cuts the picture into fewer tiles, the line says so (*Tile 864 → 14 tiles, now 24*) and one click takes it. Ignore it and nothing changes: it never decides for you.
- **Wire a mask and the tiles follow its shape**: no fixed grid, the tiles go where the mask is — a chain along a diagonal arm, a block on a compact body, one tile for a small head. Every tile also comes out with its own piece of the mask (inpainting), and Merge sews back only those, faded into the original outside. **Every tile** instead tiles the whole picture and lets the mask ride along. After a **Crop**, wire its **`crop_mask`** with its `crop` (the Crop's `mask` is the whole photo's: the Split says so instead of guessing).
- **Merge measures what comes back** (x1.5, x2, a VAE that rounds a few px: nobody has to say), puts every tile home at that scale and fades the seams inside the overlap (**Feather**: live after a Run — the view and a Succy Preview after it follow the bar). The result has the picture's exact size times the scale; **▦ Seams** shows where the tiles were. Tiles that come back **out of order** (a wrong index in a loop) are recognised — each one is compared with the piece the Split cut — sewn where they belong, and the Merge says so in red.
- Only a side shorter than a tile needs **Fit**: Resize (a few px stretched, put back), Pad (filled, cut off again) or Crop (a few px cut, the originals put back).

### 🖼️ Load Image & Resize
One loader that also resizes, and shares what it holds with the rest of the pack **live**, no Queue.
- **Image**: drop / paste / 📂 a picture (or wire one in) and draw the mask right on it — box and brush, grow, feather, like Crop. Nothing drawn = an empty mask, like ComfyUI's Load Image; the picture's own transparency counts as mask too.
- **A mask on the wire is a starting point, not a cage**: it becomes the base, and the box, the brush (paint *and* erase), grow and feather keep working on top of it — and if it comes from another live Succy node, you see it on the picture right away.
- **Folder**: the input folder, one of its subfolders, or any full path. **Next** hands out the following picture at every execution — a Run, a ▶ of a **Pause** — and `is_last` turns true on the last one. Inside a **While**, use **Pick one**: wire the While Start's `value0` into Index Pick (that wire is what puts the Load inside the loop) and `is_last` into the stop condition (`b != True`). The 📂 opens the big **Windows Explorer folder window** (address bar, back / forward, search; on other systems, the built-in folder browser). A strip of thumbnails shows where you are; click one to go on from there (or to pick it, in **Index** mode).
- **Resize** moves picture and mask together, so they always match (handy before a second sampler or an inpaint): **W × H** with Fit / Fill / Pad / Stretch, an anchor, borders in a flat **Color** or **Blur** (the picture's own edge stretched and blurred: no shapes for the sampler to copy) and an **Outpaint** switch for them, or **Scale** (megapixels, then scale by). Sides snap to a *Multiple of* (1 = untouched).
- **Live**: any Succy node wired to it — Stitch's replacement, base or mask, Crop's image or mask, Any — sees the picture right away, and follows when you change it. **Edit mask** shows the picture you're drawing on; **Result** shows what leaves the node (resized, mask and all).

### 🔁 Loop & While
**Loop Start / Loop End** repeat a piece of the graph N times, carrying values from one pass to the next. **While Start / End** keep going until your condition says stop. Four nodes, one idea: loops without copy-pasting the same chain ten times.

### ⏸ Pause Execution
Stops the workflow right where you put it and waits for you. **Continue** or **Stop**, with a timeout that decides for you if you wander off (1 s to 1 h). It plays a little ding when it's waiting, passes any type through, and survives undo, reloads and subgraphs. While it waits it behaves exactly like the **Global pause** below: coloured borders, and whatever you change counts when you press **Continue** (or the ▶ in the top bar), no restart. Inside a started Loop / While your edits wait for the next Run.

**Her house rules** (she doesn't like repeating herself):
- **Switched on = she always stops.** Even when everything before her is cached and nothing changed. A Pause that skips the date is no Pause, darling.
- **Continue without touching anything = nothing is redone.** The KSampler after her stays in the cache and finishes in a blink. No wasted GPU, no wasted mood.
- **Continue after touching something = only what you touched is redone**, plus whatever depends on it. Change the cfg or the seed of a sampler and just *it* runs again.
- **Touch something *before* her** (a prompt, a Bool, a value) and the chain behind it runs again, with **one single pause**, not a second one. I only ask once.
- **Stop** while she waits ends the run, politely and completely.
- Subgraphs are no wall: the Pause, the switches and the borders all see through the box.

### ⏸ Global pause (top bar)
Not a node: the ⏸ at the head of the progress bars holds the **whole run** between two nodes. The node at work always finishes (a KSampler ends its steps), then everything waits for you. While it waits (from this ⏸ or from a **Pause Execution** node) the workflow bar turns **violet**, so you always know who's holding the leash; orange is kept for the other moment, "pause asked, waiting for the busy node to finish". The borders tell you what an edit will do: **green** = still to run · **amber** = already through, but something still to run reads it, so a changed value runs again *now* · **red** = done, a change waits for the next Run. **▶** goes on, **Stop** ends it.
- **Change your mind while it waits**: edit any value and press ▶. A green node takes the new value in this very run. An amber node runs again *now* — flip a Bool or an Any switch and the conditioning, latent, number or picture behind it is swapped before the sampler starts. Any type, inside subgraphs too.
- **Any changes her mind while you wait**: switch her choice (Index, Bool or Auto, or even move the cable) during the pause and ▶ uses the *new* choice: the reader gets the new source and whatever it needs runs now. No restart, no second pause.
- **What waits for the next Run**: red nodes (nothing still to run reads them), added / removed wires, new nodes, and wires moved on a node nothing still to run reads. (A wire moved on a node that something still to run reads counts *now*: that's exactly how an Any switch works.)
- **A started Loop / While is a closed world**: once it has begun, everything inside it counts as through (red). To stop *inside* a loop, use the **Pause Execution** node.
- Want to know what ▶ did with your edits? Settings → Monitor → **Pause log**: one short line in the console. Off by default, because nobody likes a chatty partner.

### 📊 Top bar: monitor and progress bars
Not a node: the head of the ComfyUI window gets a little dashboard, right next to the Manager button. You wanted to know who's sweating? Now you do. 💦
- **Resource tiles**: **CPU, RAM, VRAM, GPU, HDD**, usage and temperature in the same tile, fixed widths so nothing dances around. ComfyUI-grey by default; yellow from 75 %, red from 90 % (temperatures 70° / 83°). Hover a tile for the details: CPU per core, VRAM with the list of loaded models (what sits in VRAM and what spilled into RAM), GPU watts, the disks of `output` and `models`. VRAM and RAM split in three: ComfyUI's models · its working memory · everyone else's programs.
- **Two progress bars** in the top row: the whole **workflow** (done / total, %, time, time left) and the **node at work** (name, steps, it/s, time, time left). **Click a bar and the canvas flies to that node**, even into a subgraph. Nodes with no steps (loaders, VAE...) get a slow, calm glow instead of a nervous stripe. They hide a few seconds after the end.
- **⏸ / ▶** at the head of the bars: the Global pause (see below). The bars turn **violet** while paused.
- **Settings → Succy Pack → Top bar**: switch the whole thing, each tile, the bars, their position and the refresh rate on or off. A pink **⚙** sits next to the Run button: the little door of the pack's own menu.
- It needs `psutil` for the numbers; a missing source just hides its tile (no GPU load or temperature without `pynvml`, and the tile says so). Nothing breaks if ComfyUI moves its toolbar around: the monitor simply floats.

### 🎬 The film machine (MiniMax H3 and MiniMax H3 Image)
Long MiniMax H3 films, scene by scene, written by your local LLM and made by **your own sampler**. The Director doesn't load models, it directs them: ComfyUI's own loaders and KSampler do the work. The Director's ⚙ picks the **model family**: **MiniMax H3** (video with sound) or **MiniMax H3 Image** (one still per scene).

**Minimal wiring, video (MiniMax H3)**
1. **Who**: one `Succy - 🎭Subject` per person, creature, outfit, prop, place or look, chained `cast` → `cast` (or side by side into a `Succy - 🎭Cast Stack`). The last `cast` goes into the Director's `cast`.
2. **What**: one `Succy - 🎞️Scene` per scene, chained `scenes` → `scenes` (the order of the film; a `Succy - 🎞️Scene Stack` reorders or mutes them). The last one goes into the Director's `scenes`.
3. **The writer**: a `Succy - 💋LLM` into the Director's `engine` (optional: `engine (sees)` and `engine (hears)` for the ✨ of pictures and sound).
4. **Make it**: Director `run` → (optional `Succy - 🔎Scene Inspector`) → `Succy - 🌉Scene Bridge` `run`. Wire ComfyUI's loaders into the Bridge (`model`, the minimax `clip`, the video `vae`, the `audio_vae`), its `model` / `positive` / `negative` / `latent` / `seed` into your KSampler, the KSampler's latent and the Bridge's `run` into a `Succy - 🎞️Scene Collect`. Out come `images`, `audio`, `fps`: your Video Combine / Save Video takes it from there.
5. **Optional**: a `Succy - 🎵Audio Track` into the Director's `track` (the film's soundtrack), a second pass with `Succy - Chain Upscale` (below).

**Minimal wiring, stills (MiniMax H3 Image)**: the same graph, family switched on the Director's ⚙, an image checkpoint and a VAE that makes single stills (the Bridge warns when a video VAE is wired; no `audio_vae`). Each Scene makes one picture.

### 🎭 Subject & Cast Stack
- **`Succy - 🎭Subject`**: a name (`@Anna`), its pictures, voices and clips, and a description (yours, or ✨ written by the Director's engines). Seven **Subject types**, each with its coloured dot: 🔵 **Character** and 🟢 **Creature** act; 🩷 **Cloth** is worn, 🟡 **Item** is held, 🟠 **Background** is stood in; 🟣 **Style** is how the picture is rendered (medium, light, grade, texture), not a thing in it; 🎬 **Video** holds reusable video clips and animated GIFs (with trim/metadata, ✨ timestamped reading, per-scene role, `♪` sound toggle and free-text intent).
- **✨ Split & focus controls** inside `PICTURES & CLIPS`: switch between **Together (1 call)** and **Each photo** (when a Scene turns off some of a Subject's photos, `Each photo` withholds those off photos' descriptions from the writer too), and between **Per-photo** focus and a shared resizable **Global focus**.
- **`Succy - 🎭Cast Stack`**: Subjects wired side by side, reordered with `↑` / `↓` and switched `ON` / `OFF` without touching a cable.
- **Subgraph packing**: select 2+ Subjects or Scenes (plus their loaders) and right-click to pack them into a tidy native Subgraph with a control face on the outside (`+ Char` / `+ Scene`, a click jumps inside).
- **Collapse / Expand** on the Subject (the name + a line: pictures, voices, who wrote the look): compact face, wires stay plugged.

### 🎞️ Scene
- **The story**: `@Anna` brings a Subject in (all her pictures). **`#Anna [ ... ]`** is what she makes *heard*: `"quotes"` = a line in her voice, other words = a sound of hers (laughs, growls), an `@audio_N` = that sound file comes from her. A quote spoken by someone who is not a Subject (*"…and a robot voice answers: "Hello""*) stays a **voice outside the Cast**: nobody's sample is borrowed for it. **Prompt source**: LLM (the writer turns your words into the prompt) or Text (your finished prompt, `@Name` becomes the tag). Unsaved text drafts stay put across workflow switches and reloads.
- **The CAST**: pick who is in the scene, then click their pictures / voices / clips off for that scene only (her back view: one photo instead of all). What is off goes neither to H3 nor to the writer; a pill says what the scene sends (`▣ 3 · ♪ 1 · ▶ 0`), red past H3's places. An empty CAST is the scene before's.
- **Video Edit & animated GIFs**: mark a local clip or a Cast `Video` clip as **Edit** (instead of Reference) and the Scene automatically locks to its exact edit duration, passes its `♪` sound cleanly when kept, and carries your per-scene `intent` so the writer changes only what you asked for. Animated `.gif` files drop in as real silent video clips too.
- **`[Copy previous scene]`**: the scene before's CAST, story, prompt source, seconds, Attach and mode in one Ctrl+Z step (not its files, not its seed; in Image only CAST, story and prompt source).
- **How a scene joins the one before**: Latent relay (the last frames, still latent: picture and sound together), Last frame (+ sound), Carry clip, or a clean New shot. You give the seconds you want to *see*; the transition frames are rendered and cut for you. Each Scene has its own **Seed** on its top row (-1 = the Bridge's base seed + the scene number).
- **Collapse / Expand** on its top row: the CAST and the story stay, wires stay plugged.

### 🎬 Director
- **Sequential writing** (MiniMax H3): with `calls` = one per scene (the default) the writer gets the film one scene at a time, in order, each with what the scenes before it left (who is where, what they wear, the last framing); *whole film* sends it in blocks, for big models. The code writes what matters (which attachment is which `<Picture i>` / `<Video k>` / `<Audio j>`, the timing on the clip H3 really makes, who speaks), the LLM only writes what happens. Every answer is checked; a wrong one goes back with its errors (`retries`, 1 by default), still wrong = the scene stays red.
- **Succy Protocol** (Director ⚙, On in a new Director; a saved workflow keeps its choice): a Sequence Diary in plain Python (who left the frame and by which edge, the locked visual style, reset on New shot) plus silent reactions for active CAST members nobody mentioned. Off = the original behaviour and cache. Works only with MiniMax H3 video and LLM scenes: with H3 structured or MiniMax H3 Image it does nothing, and your choice stays.
- **The engines live on the Director**: `engine` (the writer), `engine (sees)` and `engine (hears)`. Every ✨ of the film is asked there, grouped by model (first the one that hears, then the one that sees, each loaded once and sent home), then the writer — and only the Subjects actually used in active Scenes get ✨ described, leaving idle backstage Cast members asleep. Subjects carry only `cast`, Scenes only `scenes`; their faces show the last ✨ or "✨ needs a Director Run".
- **Live family switching**: wire the Director's `family` input from a `Pick Combo`, a `Primitive`, or a promoted switch on a Subgraph and Director, Scene, Bridge and Collect flip **live** between `MiniMax H3` and `MiniMax H3 Image`, no Queue needed.

### 💋 LLM
Your local LLM writes the prompts. Default server: an OpenAI-compatible one on `http://127.0.0.1:8080/v1` (llama-swap, llama.cpp, LM Studio, Ollama `/v1`...); the models come from its list. Its `engine` output goes to the Director.
- **Same question = no call** (a cache on disk).
- **Does it really hear?** 👂 Test plays it a tone and a silence: voices and sounds go only to a model that got both right. After the last scene the model is unloaded (llama-swap `/unload`) so H3 has the VRAM.
- **Collapse / Expand** next to Local / API folds the face down to the model and the Run's status line; wires stay plugged.

### 🔎 Scene Inspector
The last word on the Director's scenes: put it on the `run` wire between the Director and the Scene Bridge (one in, one out).
- One scene at a time (◀ N ▶): switch a medium off for that scene, write its prompt by hand (**Manual**), or tell the Director's own writer what is wrong (**LLM**: "Anna walks to the left", "I spoke too fast") with its own seed. Same request + same seed = no new call.
- Only the scenes you change are made again (and the ones joined after them); **↺ Restore original** gives the Director's text back, and so does unplugging the node.
- The **Seed** is the scene's Scene seed, both ways. Big changes (movement, lines) belong to the first pass.

### 🌉 Scene Bridge + 🎞️ Scene Collect
Your own sampler makes the film, one scene at a time: Bridge before it (conditioning with the join to the scene before, the empty latent, the scene's seed), Collect after it (keeps each take, glues the film with its sound).
- **Memory** (on the Bridge, every pass its own): **RAM** (default) = a scene already made never wakes your sampler; change scene 3 and only 3 (and the scenes joined after it) go round again; closing ComfyUI = back to zero. **Disk** = as RAM, plus each scene and its decoded film in a folder you choose (⚙), still there after a restart (no folder chosen = works as RAM). **Off** = every Run makes every scene again.
- **Next Run, before you press it**: the Bridge says what the next Run will make again — `redoes 2-3 · 1 from memory` — as you change the graph (hover it: the why of each scene). Where the writer may rewrite a prompt it says `maybe`, never a promise.
- **Size & `Match Edit`**: Width × Height make the shape, MP takes it to that many megapixels, Scale has the last word; every one has its ring (take it from a wire). With an **Edit** video or **Edit source** photo in play, **Match Edit** lights up green to lock Width × Height to the source's exact aspect ratio (greyed out so nobody nudges them), while MP and Scale stay yours to play with.
- **The faces say it**: `PASS 1 · 2/3`, encoded or in memory, the seed; on the Collect what it redid, `RAM · 4 scenes · 120 MB`, `768×512 · 121 frames · 24 fps`, green **⟳ Update** when ready, **🔇 Mute** to hush the preview player, and restored original Edit clip audio on video edits. Double-click a video or still — or press **⛶** — for the full zoom/pan **Lightbox** (with automatic pause on the mini-player so two tracks never moan over each other).
- **Less waiting**: the Bridge encodes the words of every scene to make before the first sampler (the text encoder loaded once, then sent home), and the Collect decodes only the takes that are new.
- **A second pass that joins like the first**: wire a Collect's `run` into another Bridge, your upscale and sampler after it. A Latent relay scene starts held on the scene before *as made in this pass*, so the joins stay clean, picture and sound. **🔁 Re-sample audio | 🔒 Retain audio**: Retain keeps the pass before's sound exactly (pair it with a low denoise). Your sampler's model must come from that Bridge (a LoRA between is fine): the Collect says it if not.

### 🎵 Audio Track · Sound · Chain Upscale · H3 Hybrid · Model Patch
- **`Succy - 🎵Audio Track`**: one master soundtrack for the whole film, cut into pieces on a waveform, one per scene (a new track is born with a **5 s** first cut). Each piece is **Guide** (H3 makes the scene *on* your audio: lip-sync, rhythm) or **Under** (H3 generates freely, the Collect lays the piece under that sound), with an optional lyric. One wire into the Director's `track`.
- **`Succy - Sound`** *(⚠️ **Pending · never tested**)*: meant to generate one AUDIO clip from SFX / audio-generation models, adapters or cues — but I haven't run it live or put it through its paces yet, so consider it our next big titan waiting in the dark. Peek if you're curious, just don't build anything precious on it until I spank it into shape.
- **`Succy - Chain Upscale`**: the spatial upscale of a second pass, between that pass's Bridge `latent` and your sampler, for H3 latents (the sound branch kept). Three engines: **Model** (an H3 latent upscale model), **Math** (interpolation) or **Pixel** (VAE decode, an upscale model, encode again); `run` optional. Out come the bigger `latent` and its `noise`.
- **`Succy - 🧬H3 Hybrid`** loads the H3 checkpoint (Hybrid = Motion + Voice layers, Single = Motion only). Its **Compiler safe** (`Auto`, the default) and the **Aimdo Safe Compiler** card of **`Succy - 🧩Model Patch`** keep patched H3 models running on ComfyUI builds where aimdo's malloc-graph compiler would crash.

### 🖼️ MiniMax H3 Image (stills)
- **One independent still per scene**, from the selected pictures only. Nothing is deleted when you switch the family: the video-only controls (First / Last, joins, voices, clips, audio) turn **grey** and come back as they were when you switch back.
- **Image Edit**: toggle any photo in Scene `References` from **Reference** to **Edit source** to lock that photograph's framing, camera angle, lighting and background while swapping your Cast Subjects cleanly into it — paired with green **Match Edit** on the Bridge.
- **The result**: the Collect shows the stills as a gallery; click one (or **⛶**) for the **lightbox** (wheel = zoom around the mouse, drag = move, 1:1 / Fit, double click = fit, ← / → the others) and **⬇** downloads it.
- **Distilled (PDD) checkpoints**: use **`lcm`** + **`simple`**, as many steps as the checkpoint's `pdd_steps` (6, for example) and **CFG 1.0**. The Bridge reads `pdd_steps` from the checkpoint and only *warns* when your sampler's steps differ: it never changes them. Load it with **`Succy - 🧬H3 Hybrid`** (Compiler safe on `Auto`) and keep **Aimdo Safe** on in your Model Patch; a `MiniMaxH3SigmaShift` inside a **Model Patch** is skipped by itself on a PDD grid (a console line says so).

### 🖥️ Console
*ComfyUI's terminal, dragged right onto your canvas — no tab-hunting when a run goes naughty.*
- **Live telemetry, even collapsed**: keep the 2-line display tucked in (`Stats`: run status, duration, error & warning counts; `Live`: current step / progress bar ticker) or expand the full scrolling log (`Auto-scroll`, `All / Err`, `Clear view`, resizable grips). No Queue needed to watch or copy logs.
- **One-click Copy**: grab `Startup`, `Last Run`, `Errors` or `All` straight to the clipboard.
- **✨ Ask LLM**: wire a `Succy - 💋LLM` `engine` into the console, tick whichever blocks (`Startup`, `Last Run`, `Errors`) you want to attach, type your question and hit **✨ Ask** — no Queue, no leaving the graph. Optional **🌐 Web** (Off by default) searches GitHub Issues (with DuckDuckGo fallback) and hands back clickable sources right under the answer.

### 🧹 Clean VRAM
Passes anything straight through while it empties your VRAM on the way. Three moods: **soft** (clear the cache), **hard** (unload every model), **nuke** (and then some). Set a free-VRAM threshold and it only bothers when it needs to. It cleans on **every** Run, even when its own neighbours come out of the cache, and it never makes the stage after it start over. A live VRAM reading sits right on the node, and it reports how much it freed.

### 🏷️ Label / Note
Notes that refuse to be boring: animated backgrounds, text styles, borders, overlay patterns, palettes and fonts, all chosen from a style menu. Optionally fed by a text input during a run, so your notes can tell you what just happened.

### 🔀 Reroutes, but sexier
Not a node: it upgrades ComfyUI's **native reroutes**.
- **50 wire effects** (neon, electric, dragons, aurora, glitch, data streams…), inherited down a reroute chain.
- A **Connections** panel to see and change where a reroute comes from and where it goes.
- Easier grabbing and snapping of wires.

### 🖱️ Right-click, darling
Not a node: a few extra treats on top of ComfyUI's **right-click on the empty canvas**. ComfyUI's own menu stays exactly where it was, just under mine. 💋
- **▶️ Queue** when nothing is running — and the moment something runs it turns into **🛑 Force Stop Queue**: the queue is wiped and the job is interrupted. A custom node that ignores the polite stop gets the interrupt thrown *inside* its own thread; if it's stuck somewhere nothing can reach (one endless GPU call), I tell you so and offer a reboot. No more killing the whole console window.
- **✨ Free VRAM — soft**: empties the CUDA cache, your models stay loaded. A quick breath, usually a little room. **🔥 Free VRAM — unload all**: every model out, cache dropped, a clean bed. Both tell you how many GB they freed.
- **⏻ Reboot ComfyUI**: restarts the server **in the tab you're in** — no new browser tab popping up every time. The tab waits, and reloads itself the moment ComfyUI is back, even if you wandered off to another tab meanwhile. It asks first only if there's something in the queue. (ComfyUI Desktop uses its own restart.)
- **💎 Succy - Primitive** and **📄 Succy - Preview**: dropped right where you clicked. Because some things are needed *all the time*.

### 🧳 Subgraphs, with all your toys
Wrap Succy nodes in a subgraph and wire one of their widgets to a subgraph input: that widget **shows up on the box**, ready to touch (an Any's Index, a Multi Math value, a Primitive, a Crop setting, the Pause timeout, the lot). Change it on the box and the node inside gets it on the next Run, or on ▶ in a pause — and promoted switches driving live chains (like `Bool → Primitive → Convert → Pick Combo → Director.family`) update downstream Succy faces **live** the instant you touch them. Save, reload, it's still there. The **EXT dot** of a widget works as a door too, and converting nodes to a subgraph keeps their sockets in the order you left them. ↶ ↷ work inside subgraphs too. Nothing to set up. 😈

### ✨ Everywhere
Every input and output name becomes a **chip**: click it and pick what to connect from a filtered list, no wire dragging across half the canvas. A connected chip shows **Node (output)**, so you always know who's feeding whom.
- **The little dot (EXT)**: almost every widget has a dot before its label. Click it and the widget becomes a socket, so a wire can decide the value; click again and it's a widget again. Drag a wire onto the dot and it lands right there. Dropdowns too.
- **↶ ↷ on every node**: two small arrows in the title bar, next to the heart. They undo / redo **only that node's values**, up to 30 steps each, and play nice with ComfyUI's own Ctrl+Z (positions, sizes and wires stay Ctrl+Z's business; brush strokes have their own Ctrl+Z, one stroke = one step).
- **No dead wires, ever.** A socket that no longer applies leaves *with its wire*, and a node that changes type lets go of what no longer fits. No wire left hanging, darling; I don't do loose ends.
- **A colour picker that behaves**: one look, everywhere (Primitive Color, Fill, Pad, Crop, Label...): saturation area, hue bar, alpha bar, Hex / RGB, and every number typeable.
- **Tooltips** that show up when you stop moving the mouse and go away when you go.

---

## Good to know
- **Fonts for Label / Note** come from Google Fonts through a tiny built-in proxy (only `fonts.googleapis.com` / `fonts.gstatic.com`, nothing else). ComfyUI's own security policy blocks remote fonts, so the pack serves them itself.
- **Pause** and **Crop/Stitch with retouch** hold one execution slot while they wait (up to 1 h). That's the price of making the workflow wait for you.
- **Load Image & Resize, Folder mode**: a full path can point anywhere on the computer that runs ComfyUI (like other folder loaders). Its thumbnails route only answers ComfyUI's own page and only with picture files of that folder.
- **Live link**: Succy nodes ask each other for a reduced picture while you edit; the full size is computed only on Run, Copy and Download. Primitive (Image / Mask), Any, Load, Crop and Stitch send; Crop, Stitch, Load, Any and Preview receive. **Empty → Block** needs a ComfyUI that has `ExecutionBlocker` (anything recent); otherwise it hands out nothing, as in the plain mode.
- **Smart cache**: the pack tells ComfyUI which values are really new. Change a row of a Pick Combo, a Primitive, a Multi Math... and only what *truly* changed runs again. Switch an Any to another branch with the same result downstream and the sampler stays asleep; the branches an Any doesn't pick don't run at all. A Preview between two stages doesn't redo the second one.
- **Ctrl+Z without the freeze**: ComfyUI's own undo reloads the whole workflow at every step (up to a second of dead screen on a big graph). The pack puts the step back in place instead: wires and reroutes, nodes deleted or added, widget values (any node, not just mine), titles, bypass, colours, collapse, groups, even inside subgraphs and a deleted subgraph. Same history as ComfyUI's, just instant. The Monitor's *Ctrl+Z reloads* row counts the rare steps that still reload, and why.
- **A quiet console**: my nodes keep their chatter out of ComfyUI's terminal. Want to hear them moan scene by scene? *Settings → Succy Pack → Debug → Console talk*. Sending me a bug report? Switch on *Diagnostic lines* too: one `SUCCY_*` line per scene, everything I need to see what happened in the dark. Warnings and real errors always show.
- **LLM Request** talks to the server you type (and only on Run or 👂 Test). Its buttons list / test only servers on your PC or LAN; an API key is read from an environment variable you name (`key_env`), never stored in the workflow. Cache and test results: ComfyUI's `user/succy/llm/`.
- **Regex safety**: install the optional `regex` package and Multi Parse gets a real 2-second timeout. Without it, dangerous nested patterns are refused instead.
- **Reboot from the menu** relaunches ComfyUI with the same command line plus `--disable-auto-launch`, so the browser isn't opened a second time. **Force Stop**'s inside-the-thread interrupt is the same `InterruptProcessingException` ComfyUI uses for its own Stop: the run ends as "interrupted", nothing else is touched.
- **If a ComfyUI frontend update ever breaks something** the pack draws or patches: press Ctrl+Shift+D (the Monitor says which piece and which file), or switch the whole UI layer off with `SuccyKill.on()` in the console + F5 (`?succy=off` in the address does it for one visit). The nodes keep working with plain ComfyUI widgets. A console line also warns you when your frontend is newer than the one the pack was tested on.

---

*Made with too much coffee and not enough sleep by Succubus. Issues and ideas are welcome; flattery even more.*

If my nodes made your nights a little more fun, you know where to find me: **[ko-fi.com/succubusvyper](https://ko-fi.com/succubusvyper)** ☕💋

---

## 💋 Rights

© 2026 **Succubus Vyper** ([succubus-vyper](https://github.com/succubus-vyper)). Released under the **GNU GPL v3.0**, the licence of ComfyUI itself, with one extra term: **keep my name on it** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

Take it, use it, fork it, learn from it, build on it, even sell what you make with it. Two things, darling: **what you build on my code stays open** (GPL, source included, same licence), and **my name stays on it**, where your users can see it, something like *"Based on ComfyUI-Succy-Pack by Succubus Vyper"* with a link back here. And if it's only an *idea* of mine that seduced you, a little *"inspired by Succubus Vyper"* is the polite way to say thank you. Borrowing is flattering; borrowing without a kiss on the cheek is just rude. 😈

*Version 0.1.0 and everything before it, up to the release of 9 November 2026, stays under the old MIT License with attribution. From 0.2.0 on, it's the GPL.*

Standing on lovely shoulders: **Scott Mudge** (the H3 hybrid finding) and **madebyollin** (taehv). Details in [NOTICE](NOTICE).
