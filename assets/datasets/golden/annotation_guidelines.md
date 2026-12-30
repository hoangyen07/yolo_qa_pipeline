# Annotation guidelines

Rules for labelling the golden dataset, so that two people labelling the same
image reach the same result.

1. **Box:** fit it tightly around the visible part of the object. Do not guess
   the hidden part.
2. **Occluded or cut off:** label the object if its class is still recognisable.
3. **Small or distant:** label it if it can be identified at original size
   without relying on context.
4. **Crowds:** label every person or object that can be told apart. If that is
   not practical, reject the image.
5. **Reflections:** label recognisable objects in mirrors, as COCO128 does in
   000000000208.
6. **Motion blur:** fit the box to the sharp part of the object, not its trail.
7. **Depictions:** statues, drawings and photos of people are not `person`.
   Stuffed animals are `teddy bear`.
8. **Unclear class:** leave it out and record it under known issues.

## Boxes

Labels store the box centre and size as fractions of the image. To get pixel
corners:

```text
x1 = (center_x - width / 2) * image_width
y1 = (center_y - height / 2) * image_height
x2 = (center_x + width / 2) * image_width
y2 = (center_y + height / 2) * image_height
```

Every corner must lie inside the image, and width and height must be positive.

## Review checklist

- Is any clearly visible object unlabelled?
- Does every label have the right class?
- Does every box fit tightly around its object?
- Is every object labelled only once?
