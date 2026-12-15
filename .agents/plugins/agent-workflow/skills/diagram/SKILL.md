---
name: diagram
description: Draw or change an architecture or flow diagram so that people and AI agents read it the same way. Use when asked to draw, update or explain a diagram of the system, a service, a flow or a deployment.
---

# Diagrams that agents can read

1. **Text, not pictures.** Write the diagram in Mermaid inside a Markdown file (```` ```mermaid ````). GitHub renders it; agents read it as text. A picture alone (PNG, SVG) is not enough: if one is needed, keep its Mermaid or a table of the same boxes and lines next to it.
2. **Names from the code.** Boxes and labels use the ids that the code and contracts use (service ids, port names, port numbers), never nicknames.
3. **Every line has a label:** what goes over it and how (port, protocol, file or shared memory).
4. **One level per diagram (C4):** context (systems, people), containers (services, servers, databases, frontends), or components inside one service. Do not mix levels.
5. **A short paragraph under each diagram:** the question it answers and what is left out.
6. **Single source of truth.** Where the flow between services is declared in code or configuration (manifests, site files), do not copy it by hand into a diagram that will go stale: draw by hand only the context and container levels; a detailed flow is generated from the declarations, or links to the page that shows it.
7. **Where.** Next to the architecture text it illustrates, in the owning `architecture/` folder ("Where documents live" in `CONTRIBUTING.md`). Run the documentation check after the change.
