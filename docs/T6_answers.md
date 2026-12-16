# T6 answers - Person A: Inverse Warping (bilinear, NumPy only)

Write each answer in YOUR OWN words after reading `scratch/warping.py`. The hints are only
pointers; the discussion is oral and individual.

1. Why do we warp "backwards" (inverse warping) and not "forwards"?
   (hint: what happens to some output pixels if you push every source pixel forward?)
   Answer:

2. What is bilinear interpolation? What are the 4 weights? How is it different from nearest neighbour?
   (hint: `bilinear_sample`, fx and fy)
   Answer:

3. How was the code vectorized? Why is it faster than two Python loops over the pixels?
   (hint: `np.meshgrid`, whole-array operations)
   Answer:

4. What value do output pixels get when they come from outside the source image? Why?
   (hint: border handling, compare with cv2.warpPerspective)
   Answer:

5. What is the relation between H and the inverse matrix? Why is the denominator (third row) needed?
   (hint: homogeneous coordinates, perspective division)
   Answer:

6. The result differs from OpenCV by at most 1 grey level. Where does that tiny difference come from?
   (hint: OpenCV uses fixed-point weights)
   Answer:
