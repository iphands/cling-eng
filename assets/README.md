# The logo

Sound goes in on the left and comes out as lines of text.

| File | For |
|---|---|
| `logo-light.svg`, `logo-dark.svg` | the README and page headers, on light and on dark |
| `logo-stacked-light.svg`, `logo-stacked-dark.svg` | where there is more height than width |
| `mark.svg` | the picture without the name, on either |
| `icon.svg` | the tab of a browser, and avatars; drawn for small sizes |
| `social.svg` | the picture that shows with a link, 1280 x 640 |

Blue `#1A8CFF` to `#0062F5`, ink `#0B1B3A`, and `#F2F6FC` on dark. The letters are outlines (Noto Sans ExtraBold Italic), so no font is needed.

`png/` has the same as PNGs, for where SVG doesn't work, such as link previews. The leak check allows PNGs only there. After a change, make them again:

```sh
cd assets
for f in logo-light logo-dark; do rsvg-convert -w 1200 $f.svg -o png/$f.png; done
for f in logo-stacked-light logo-stacked-dark; do rsvg-convert -w 1000 $f.svg -o png/$f.png; done
for f in mark icon; do rsvg-convert -w 512 $f.svg -o png/$f.png; done
rsvg-convert -w 1280 social.svg -o png/social.png
rsvg-convert -w 180 icon.svg -o png/apple-touch-icon.png
rsvg-convert -w 32 icon.svg -o png/favicon-32.png
```
