import adsk.core
import adsk.fusion
import traceback

def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)

        if not design:
            ui.messageBox('Please switch to the Design workspace before running this script.')
            return

        # 1. Select the airfoil .dat or .csv file
        file_dlg = ui.createFileDialog()
        file_dlg.isMultiSelectEnabled = False
        file_dlg.title = 'Select Airfoil Coordinate File (.dat or .csv)'
        file_dlg.filter = 'All Files (*.*);;Airfoil Files (*.dat; *.csv)'
        if file_dlg.showOpen() != adsk.core.DialogResults.DialogOK:
            return
        filepath = file_dlg.filename

        # 2. Prompt for X-direction offset (supports units like "1 m", "1000 mm", "-250 mm")
        x_input, cancelled = ui.inputBox(
            'Enter X-direction offset from origin (e.g., "1 m", "1000 mm", or "-50 cm"):',
            'Airfoil X-Offset',
            '1 m'
        )
        if cancelled:
            return

        # 3. Prompt for chord length
        chord_input, cancelled = ui.inputBox(
            'Enter airfoil chord length (e.g., "200 mm", "0.25 m"):',
            'Airfoil Chord Length',
            '100 mm'
        )
        if cancelled:
            return

        # Convert user inputs into Fusion's internal unit (centimeters)
        units_mgr = design.unitsManager
        try:
            x_offset_cm = units_mgr.evaluateExpression(x_input, 'cm')
            chord_cm = units_mgr.evaluateExpression(chord_input, 'cm')
        except Exception:
            ui.messageBox('Invalid number or unit format. Try examples like "1 m" or "250 mm".')
            return

        if chord_cm <= 0:
            ui.messageBox('Chord length must be greater than zero.')
            return

        # 4. Parse coordinates from .dat or .csv
        points = adsk.core.ObjectCollection.create()
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue

                # Support both comma-separated (.csv) and space/tab-separated (.dat)
                parts = line.replace(',', ' ').split()
                if len(parts) < 2:
                    continue

                try:
                    norm_x = float(parts[0])
                    norm_y = float(parts[1])
                    norm_z = float(parts[2]) if len(parts) >= 3 else 0.0
                except ValueError:
                    # Skip text header lines (e.g., "NACA 2412")
                    continue

                # Skip Lednicer point-count header lines if encountered (values > 2.0)
                if abs(norm_x) > 2.0 or abs(norm_y) > 2.0:
                    continue

                pt_x = (norm_x * chord_cm) + x_offset_cm
                pt_y = norm_y * chord_cm
                pt_z = norm_z * chord_cm
                new_pt = adsk.core.Point3D.create(pt_x, pt_y, pt_z)

                # Prevent consecutive duplicate points (common at leading edge 0,0)
                if points.count > 0:
                    prev_pt = points.item(points.count - 1)
                    if new_pt.distanceTo(prev_pt) < 1e-6:
                        continue

                points.add(new_pt)

        if points.count < 3:
            ui.messageBox('Could not find enough valid coordinate points in the selected file.')
            return

        # 5. Use active sketch if editing one, otherwise create a new sketch on XY plane
        root_comp = design.rootComponent
        active_sketch = adsk.fusion.Sketch.cast(app.activeEditObject)
        sketch = active_sketch if active_sketch else root_comp.sketches.add(root_comp.xYConstructionPlane)

        # Draw the spline
        spline = sketch.sketchCurves.sketchFittedSplines.add(points)

        # Auto-close open trailing edges with a straight line so the profile is extrudable
        first_pt = points.item(0)
        last_pt = points.item(points.count - 1)
        if first_pt.distanceTo(last_pt) > 1e-6:
            sketch.sketchCurves.sketchLines.addByTwoPoints(
                spline.endSketchPoint,
                spline.startSketchPoint
            )

    except Exception:
        if ui:
            ui.messageBox('Script failed:\n{}'.format(traceback.format_exc()))