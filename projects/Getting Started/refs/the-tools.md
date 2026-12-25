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

**Tags and categories.** A tool can carry tags (`TAGS = ["web"]`). When a ProSys is set to lazy load, its tools reach the model as a short list by category with two tools — `list_tools` to look inside a category and `use_tool` to run one — so a small model is not buried under a pile of cards.

**Keys.** If a tool needs a login or an API key, the person saves it in the Vault (Tools, then Vault) under a name, and the tool reads it with `vault.get("that_name")`. Never ask the person to paste a key into the chat.
