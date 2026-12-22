def input_cropped(d):
    g = d.get('geometry', {})
    a = g.get('routing', {})
    return (g.get('state') == 'visible_part_only'
            and a.get('decision') == 'fastest_grid'
            and a.get('fastest_decision') == 'short_unet'
            and not a.get('fastest_error')
            and 'У края кадра построена видимая часть сетки.' in g.get('warnings', []))
