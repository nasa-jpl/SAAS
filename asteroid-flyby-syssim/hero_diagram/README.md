# Spacecraft NSP hero diagram

## Build

Keep the `assets/` folder beside `spacecraft_nsp_hero_diagram.tex` and run:

```sh
latexmk -pdf spacecraft_nsp_hero_diagram.tex
```

Requires a standard TeX Live installation with TikZ, standalone, Latin Modern,
graphicx, amsmath and amssymb. The generated PNGs are included; no network access
is required for compilation. Typography and diagram geometry remain native TikZ.

For a two-column paper, include the compiled PDF at full text width:

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{spacecraft_nsp_hero_diagram.pdf}
  \caption{Proposed neuro-symbolic spacecraft fault-protection architecture.
  Learned predicates and heritage evidence enter an explicit reasoning and
  recovery program. Dashed arrows represent offline task supervision.
  Statistical assurance of learned evidence is distinguished from conditional
  analysis of the recovery program.}
  \label{fig:nsp-architecture}
\end{figure*}
```

## Editing

The `\Text[style]{x}{y}{width}{content}` macro uses a fixed-width, top-left
anchored block with no hidden padding. Coordinates and widths are in cm.
Styles and palette are at the top of the file. Illustration areas and captions
are separate to avoid overlap. The comparison describes intended architectural
benefits, not experimental results. Logic is illustrative rather than executable
Scallop source; the training arrow does not assume differentiation through a
physical spacecraft or a discrete action-execution environment.

## Generated assets

- `assets/satellite.png`
- `assets/reaction_wheel.png`
- `assets/asteroid.png`

All three are PNGs with transparent alpha, generated with the built-in image
generation tool using the user's satellite image as a style reference. They are
monochrome clip-art illustrations, not engineering drawings.

### Shared generation prompt

Use case: scientific-educational. Generate one PNG icon for an editable LaTeX
spacecraft fault-protection figure. Input image is a STYLE REFERENCE ONLY: match
its bold simple black silhouette, rounded corners, strong white/transparent
cutouts, minimal detail, readable at thumbnail size. True transparent alpha
background, no white rectangular background, no checkerboard baked into pixels,
no gradient, no shadows, no text or border. Black and white only. Center the
complete object with small clear margins.

### Per-asset subjects

- Satellite: a stylized satellite similar to the reference, rectangular bus,
  two solar panel wings with a few large rectangular cutouts, small dish
  antenna; diagonal orientation.
- Reaction wheel: a spacecraft reaction wheel assembly: short cylindrical
  flywheel housing seen in simple three-quarter view, circular top with central
  hub, compact square mounting plate with four mounting holes. Mechanical
  spacecraft component, not a tire or ship steering wheel.
- Asteroid: one irregular lumpy asteroid with asymmetric rocky outline, three
  or four bold white crater cutouts. No tail, no orbit, no stars, not a perfectly
  circular planet.

## Content distinctions

The observation cards separate incoming data streams from the operational
questions: missed wheel unloading and whether an image can be used for OpNav.
Specific interpreted quantities appear in the heritage and learned evidence
cards. MBD is expanded in the subtitle. The assurance query asks whether
`accept_opnav(t)` and `reject_opnav(t)` can both be derived for the same state;
it illustrates a property to check, not a verified result for an implemented
program. The comparison strip emphasizes onboard health reasoning, autonomous
recovery during limited ground contact, sparse fault labels, and reviewable
response logic.

## Validation

The revised figure was rendered and visually inspected iteratively. Final checks
included text bounding boxes against the outer and inner cards, the LaTeX log,
and the alpha channels of all three PNGs.
