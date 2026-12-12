# The kit, version 1

A project's app is one HTML document. The window writes the kit into it, so `kit` is there before your own script
runs; load nothing else, since the app's frame reaches no network and no file. Draw with the kit's parts and write
plain DOM for anything they lack. The window's theme, fonts and colours reach the parts by themselves.

Every part returns an element for you to append. A part used wrongly throws a `kit.KitError` whose message names the
part and what it wanted; an error while drawing is shown in the app's place and reported to Mila.

## Starting

`kit.start( { name, version }, draw )` -- call it once. `draw( root, context )` may be async; append what you make to
`root`. `context` has `locale`, `timeZone` and `theme` (`light` or `dark`).

```html
<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Running</title></head>
<body>
<script type="application/json" id="data">[{ "date": "2026-12-01", "kilometres": 8.2 }]</script>
<script>
kit.start( { name: 'Running', version: '1' }, ( root ) =>
{
    const runs = JSON.parse( document.getElementById( 'data' ).textContent );

    root.append( kit.section( 'Distance', kit.chart( { kind: 'bars', unit: 'km',
        series: [ { name: 'Distance', points: runs.map( ( run ) => ( { at: run.date, value: run.kilometres } ) ) } ] } ) ) );
} );
</script>
</body>
</html>
```

## Pages

An app is pages, not one long page: tabs in a column at its right, and an item's own page opened from a row.

- `kit.pages( root, pages, { first } )` -- call it once, from `draw`, with the `root` you were given. Each page is
  `{ id, name, draw( page, params ), about( params ), of }`: `id` a short lowercase word, `draw` appending to `page`,
  `about` the words that tell Mila what the page shows (say the numbers the person is looking at), and `of` naming the
  tab an item's own page opens from, which makes it a page with *Back* rather than a tab. `first` is the tab shown
  first.
- `kit.open( id, params )` -- show a page; an item's page gets `params`, such as `{ date }` for a run.
- `kit.back()` -- back from an item's page.

Mila always knows which page the person is on and what it shows, from `about`; and Mila can show the app a page when the
person asks, and shows the last one again when the app opens.

## Layout

- `kit.section( title, ...children )` -- a card with a title.
- `kit.row( ...children )` -- children side by side, wrapping on a narrow window.
- `kit.note( text )` -- a quiet line of text.

## Parts

- `kit.figure( { label, value, unit, digits, change, against, better } )` -- one number with its label. `change` is a
  number, the difference from what `against` names ("on last week"); `better` is `up` (the default), `down` or
  `neither`, and colours the change.
- `kit.figures( [ figure options, ... ] )` -- figures in a row.
- `kit.table( { columns, rows, empty, onRow } )` -- `columns` are `{ key, label, format, digits, unit, align }`; `rows`
  are records. Number-like formats align to the end. `onRow( row )` makes each row open something, usually
  `kit.open( 'item', { ... } )`.
- `kit.list( { items, empty } )` -- `items` are `{ title, detail, meta }`.
- `kit.form( { fields, submit, onSubmit } )` -- `fields` are `{ name, label, type, value, choices, min, max, step }`,
  `type` one of `text`, `number`, `date`, `choice`. `onSubmit( values )` gets them by name, numbers as numbers; nothing
  is sent anywhere.
- `kit.chart( { series, kind, unit, digits, format, from, height, highlight } )` -- values over time. `series` is one
  or two `{ name, points }`, each point `{ at, value }` with `at` a date. `kind` is `line` (the default) or `bars` (one
  series). `from` is `zero` (the default for bars) or `data` (for lines). `highlight: 'last'` marks the latest point.
  Two series are drawn solid and dashed and named; for more, draw another chart.
- `kit.route( { points, height, unit } )` -- a route drawn as a line, `points` being `[ latitude, longitude ]` or
  `{ lat, lon }`, with its start, its finish and a scale in `km` or `mi`. There is no map beneath it.

## Formats

`format` in a table's column or a chart: `number`, `date`, `weekday`, `month`, `long`, `time`, `duration` (a number of
minutes, as "1 h 5 min"), `clock` (minutes as "5:32"), `text`, or a function `( value, row ) => text`. The same are
`kit.format.number( value, { digits, unit } )`, `kit.format.date( value, style )`, `kit.format.duration( minutes )`
and `kit.format.clock( minutes )`, in the person's locale and time zone.
