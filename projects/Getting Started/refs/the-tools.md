Tools are what let a model *do* things instead of only talking: read a file, run a command, fetch a web page, work out a sum.

**What a tool is.** One Python file holding one function with the same name as the file. The function's description is what you (the model) read to know what the tool does and what it takes. Nothing else to fill in.

**Where to find them.** On the ProSys page, the **Tools** button slides in a sidebar with two tabs:

- **Assigned** — the tools this ProSys's model is offered. Only these can be used here.
- **Shared** — the shelf every ProSys on this machine can reach. Press Assign on one and it is given to this ProSys.

A ProSys is given a shared tool by naming it in a note, the same way it links a note: `[[tool:read_file]]`. The Assign button just writes that for you.

**The starter tools** that come with AdonisLLM:

- `vault` — the first, permanent one. It holds this ProSys's keys and logins, sealed with a password. A model can see the *names* of the keys, never a value; a tool that needs a key is handed it only while it runs.
- `read_file`, `write_file`, `list_folder`, `search_files` — the person's files.
- `run_command` — a terminal command, with what it printed. It can do anything the machine can.
- `read_page` — a web address as clean text.
- `time_now`, `calculator` — the date, the time and exact arithmetic, so you never guess at either.
- `make_tool` — you write a new tool, and it is real and usable the moment it is made.

**Building a tool in chat.** When someone asks for something no tool does yet ("check the school lunch menu every morning"), write it with `make_tool`: give it a name and the whole Python file. By default it belongs to this ProSys; say shared to put it on the shelf for all of them. Then use it straight away to check it works, and tell the person plainly what it does.

**Drawers.** A drawer is a group of tools that belong together: the web tools, the file tools, the time tools. Drawers exist so a model is not handed a pile. Instead of thirty tool cards in front of it on every message, it sees a short list of drawers with one line per tool, opens the drawer it needs, and only then sees that drawer's tools in full.

- **When drawers are used.** When the ProSys has **Lazy load** switched on (the tick box on the ProSys page), or when the model's memory is too small to hold everything at once. With Lazy load off and room to spare, every assigned tool is simply handed over whole and there are no drawers to open.
- **How you (the model) use them.** You are given two tools in place of all the others: `list_tools` opens a drawer and shows each tool in it with its inputs, and `use_tool` runs one by name with its inputs. Open the drawer first; do not guess a tool's inputs from its one-line summary.

**How to build a drawer.** Nobody builds a drawer by hand. A drawer is made from the tags written in the tool files, one line near the top of each:

`TAGS = ["web"]`

That tool now sits in the **web** drawer. Give two tools the same tag and they share a drawer. To start a new drawer, write a new tag on a tool: `TAGS = ["school"]` makes a **school** drawer the moment that tool is assigned. To move a tool to another drawer, change its tag. A drawer with no tools left in it is gone.

**The automated tool sorting.** The sorting is done for you every time, from the tags, with nothing to press:

- Only the tools **assigned** to this ProSys are sorted. A tool on the Shared shelf that this ProSys has not been given is in none of its drawers.
- A tool with several tags (`TAGS = ["web", "school"]`) sits in each of those drawers.
- A tool with no tags sits in a drawer called **other**.
- Drawers are listed in alphabetical order.
- A tool whose file is broken is left out until it is fixed.
- The **Vault** is always there once a ProSys has any tool, in its own **keys** drawer.

The Tools sidebar shows the result at the bottom of the Assigned tab under **Drawers**, so the person can see exactly what their model will be handed. The starter tools come already tagged: **basics** (`calculator`, `time_now`), **building** (`make_tool`), **files** (`list_folder`, `read_file`, `search_files`, `write_file`), **keys** (`vault`), **system** (`run_command`), **web** (`read_page`).

When you make a tool with `make_tool`, put a `TAGS` line in it so it lands in the right drawer. If the person asks for several tools for one purpose, give them all the same tag so they arrive together.

**Keys.** If a tool needs a login or an API key, the person saves it in the Vault (Tools, then Vault) under a name, and the tool reads it with `vault.get("that_name")`. Never ask the person to paste a key into the chat.
