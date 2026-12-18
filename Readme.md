# Automatic Point Cloud Object Detection

Python workflow that **automatically detects an object standing out from a smooth surface** in a survey point cloud, outlines it, and exports the results to an interactive map and to Tableau.

**Interactive dashboard (Tableau):** [Object detection dashboard](https://public.tableau.com/views/object_detection/Dashboard1?:language=pt-BR&publish=yes&:display_count=n&:origin=viz_share_link)

![Detected object](images/wreck_2.png)
![Detected object](images/wreck_1.png)

### Parameters (constants at the top of the script)

| Parameter | Default | Meaning |
|---|---|---|
| `GRID_SIZE` | `1` | Cell size, in the units of the coordinate system (metres for UTM) |
| `THRESHOLD` | `0.2` | Elevation standard deviation per cell that flags a cell |
| `BUFFER_DISTANCE` | `1` | Buffer around the detected outline |
| `INPUT_FILE` | `wreck_2.xyz` | Input point cloud |

## Repository structure

```
.
├── automatic_object_detector.py      # the workflow (script)
├── automatic_object_detector.ipynb   # notebook version
├── requirements.txt                  # dependencies
└── README.md

```
## Author

Pablo García García · [GitHub](https://github.com/Blitu82) · [LinkedIn](https://www.linkedin.com/in/garpablo/)
