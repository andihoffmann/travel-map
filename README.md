# travel-map

Turn a year of trips into an animated route video for Instagram Reels, TikTok or Shorts.
A plane, a cruise ship or a car travels along each leg over a satellite map, the camera
follows from trip to trip, and a counter adds up the kilometres flown, sailed and driven.

![Preview](docs/preview.jpg)

Everything is drawn in code: no video editor or paid app needed.

## Features

- Vertical 1080×1920 video at 30 fps (size and frame rate are configurable)
- Satellite map (NASA Blue Marble) with hill shading, sharp coastlines and lighter coastal waters
- Curved flight arcs, dotted shipping routes and road legs, each with its own vehicle
- Automatic camera: zooms in on each trip, out again for long-haul flights
- Chapter cards with title, subtitle and date, plus an intro and a final "by the numbers" card
- All text comes from the JSON file, so any language works

## Setup

You need Python 3.9+ and [ffmpeg](https://ffmpeg.org/) on your PATH.

```bash
git clone https://github.com/andihoffmann/travel-map.git
cd travel-map
pip install -r requirements.txt
python setup_data.py          # downloads the map data into ./data (about 3 MB)
```

The default font is [Montserrat](https://fonts.google.com/specimen/Montserrat). Install it or
set another font in `settings.font`.

## Usage

```bash
cp trips.example.json trips.json        # then edit trips.json
python travelmap.py trips.json --info   # check the timeline and video length
python travelmap.py trips.json --stills 5 20 40   # preview frames as PNG
python travelmap.py trips.json my_year.mp4        # render the video
```

Rendering takes a few minutes: every frame is drawn at full resolution, so expect a few frames
per second.

`trips.json` is listed in `.gitignore`, so your own travel data stays out of the repository.

## The trips file

```jsonc
{
  "settings": { "width": 1080, "height": 1920, "fps": 30, "speed": 1.5, "font": "Montserrat" },
  "text": {
    "intro_line1": "MY TRAVEL YEAR",
    "intro_line2": "2025",
    "outro_title": "BY THE NUMBERS",
    "outro_trips": "{flights} {flights_word} · {cruises} {cruises_word}",
    "outro_earth": "= {laps}× around the Earth",
    "thousands_sep": ",",
    "words": { "flight": ["flight", "flights"], "cruise": ["cruise", "cruises"] }
  },
  "places": {
    "Zurich":  { "lat": 47.46, "lon": 8.55 },
    "Lisbon":  { "lat": 38.77, "lon": -9.13, "label": "left" },
    "Airport": { "lat": 34.43, "lon": 135.23, "pin": false }
  },
  "chapters": [
    {
      "title": "April",
      "subtitle": "Road trip through Portugal",
      "legs": [
        { "mode": "plane", "from": "Zurich", "to": "Lisbon", "date": "12 Apr" },
        { "mode": "car", "from": "Lisbon", "to": "Porto", "via": [[39.75, -8.85]], "date": "15 Apr" }
      ]
    }
  ]
}
```

**settings**
- `speed`: 1.0 is the base tempo, 1.5 plays 50 % faster.

**places**: every named stop, with coordinates.
- `name`: text shown on the map, if it should differ from the key.
- `label`: `"left"` puts the name tag left of the pin (default `"right"`); overlapping tags are hidden automatically.
- `pin: false`: no pin or name, useful for airports or transfer points.

**legs**
- `mode`: `plane`, `ship` or `car`.
- `from`, `to`: a place key, or `[lat, lon]` for an unnamed point.
- `via`: optional list of `[lat, lon]` points. Ships and cars follow them as a smooth curve, so use them to steer
  ships around coastlines. Planes always fly one arc and ignore `via`.
- `date`: free text shown under the chapter title.

Distances are great-circle distances along the drawn route, so car kilometres are approximate.

## Credits

- Coastlines and borders: [Natural Earth](https://www.naturalearthdata.com/) (public domain), via
  [world-atlas](https://github.com/topojson/world-atlas) (ISC licence)
- Satellite image and topography: NASA Blue Marble, as shipped with the
  [three-globe](https://github.com/vasturiano/three-globe) examples (MIT licence)

The map data is downloaded by `setup_data.py` and is not part of this repository.

## Licence

MIT, see [LICENSE](LICENSE).
