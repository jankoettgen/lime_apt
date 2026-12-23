# Glossary (moved)

The terms of the program and its documentation are now in the user guide,
[Appendix I. Glossary](user_guide.md#glossary): every term with what it means and the German term
(issue #118). The documents under `docs/`, the docstrings, the comments and the texts of the user
interface follow it; identifiers in the code (function and variable names) are not renamed to match.

What stays here is for those who write the documentation, not for the guide:

- **Spelling:** American (`normalize`, `color`, `center`, `neighbor`, `behavior`, `canceled`). The
  acknowledgements in the README keep their wording.
- **Terms of the development documents only** (the inventory of the legacy application, plans and
  reports), not used in the guide:

| German | English | Note |
|---|---|---|
| Altanwendung | legacy application | the MATLAB application LIME replaces |
| Nachbau, Neubau | rebuild, new implementation | "port" only where the text says it is none |
| Weg 1, Weg 2 | way 1, way 2 | full mesh pipeline, planar approximation (inventory 7.0) |
| Stufe | stage | the implementation stages of the inventory |
| Netzkette | mesh pipeline | marching cubes, `trimesh` |
| Gibbsscher Grenzflächenexzess | Gibbsian interfacial excess | after the folder name of the legacy code |
| Fassung, Variante | version, variant | "variant" where the text means a way to compute, to keep it apart from software versions |
| Urheberrecht, Rechteinhaber | copyright, rights holder | license section of the inventory |
| Trefferkarte, Detailfeld | hit map, detail panel | |
| Delle, Ausläufer | dip, tail | |

The last full version of this document is in the git history (`git show 9f733c6:docs/glossary.md`).
