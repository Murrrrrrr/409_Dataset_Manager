# ZFTail Studio Annotation Protocol

## 1. Overview

This protocol defines the annotation standards for zebrafish
tail bright-field microscopy images.

All annotations are stored in LabelMe JSON format.

The supported annotation types are:

- Vessel
- Tissue Region
- Red Blood Cell
- White Blood Cell
- Platelet

All objects should be annotated using Polygon shapes.

## 2. Category Definitions

| Category Key | Display Name | Description |
|---|---|---|
| vessel | 血管 | 血管结构 |
| tissue_region | 组织区域 | 斑马鱼尾部组织区域 |
| red_blood_cell | 红细胞 | 可识别的红细胞 |
| white_blood_cell | 白细胞 | 可识别的白细胞，不进一步细分 |
| platelet | 血小板 | 可识别的血小板 |

## 3. General Annotation Rules

1. Each independent object should have an individual annotation.
2. Polygon should be used for all supported categories.
3. The polygon boundary should follow the visible object boundary.
4. Avoid unnecessary polygon vertices.
5. Polygon annotations should contain at least three distinct vertices.
6. Avoid self-intersecting polygons.
7. Do not intentionally include unrelated background regions.
8. Use the exact English category keys defined in labels.json.

## 4. Category-specific Rules

### 4.1 Vessel

- Annotate the vessel boundary.
- Maintain a consistent boundary definition throughout the dataset.
- Avoid including unrelated tissue regions.

### 4.2 Tissue Region

- Annotate the visible tissue region.
- Follow the actual tissue boundary.
- Avoid including unrelated background areas.

### 4.3 Red Blood Cell

- Annotate each identifiable red blood cell separately.
- Follow the visible cell contour.
- Do not merge multiple independent red blood cells into one Polygon.

### 4.4 White Blood Cell

- Annotate each identifiable white blood cell separately.
- Do not subdivide white blood cells into neutrophils,
  macrophages or other subtypes in this dataset version.

### 4.5 Platelet

- Annotate each individually identifiable platelet.
- Follow the visible platelet boundary.
- Avoid merging neighboring platelets.

## 5. Difficult Annotation Cases

- For partially occluded objects, annotate the visible boundary
  when the object can still be identified reliably.
- If the object cannot be identified confidently, do not guess
  its category.
- If the boundary is ambiguous, mark the image for manual review.
- Overlapping objects should be annotated separately when
  their individual boundaries can be distinguished.

## 6. Label Naming

The following names must be used exactly:

- vessel
- tissue_region
- red_blood_cell
- white_blood_cell
- platelet

The legacy category `cell` is not supported.

## 7. File Organization

Images and annotation files are stored separately.

Example:

workspace_data/
    images/
        ZF001.jpg
        ZF002.jpg

    annotations/
        labelme/
            ZF001.json
            ZF002.json

Image and annotation files must share the same filename stem.

## 8. Quality Requirements

- Image files must be readable.
- Annotation files must be valid JSON.
- Image dimensions must match the corresponding annotation.
- Polygon coordinates must remain within image boundaries.
- Each Polygon must contain at least three vertices.
- Polygon area must be greater than zero.
- Category names must belong to the current dataset configuration.

## 9. Version

Protocol Version: 1.0

Category Library Version: 1.0