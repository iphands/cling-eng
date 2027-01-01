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

The leak check lets only text into this repository, so no PNGs. Where one is needed, such as for link previews:

```sh
mkdir -p assets/png && rsvg-convert -w 1280 assets/social.svg -o assets/png/social.png
```
