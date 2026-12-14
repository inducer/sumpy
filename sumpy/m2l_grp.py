from __future__ import annotations

from functools import cache
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

import loopy as lp

from sumpy.array_context import make_loopy_program


if TYPE_CHECKING:
    from arraycontext import Array
    from boxtree.translation_classes import TranslationClassesInfo
    from boxtree.traversal import FMMTraversalInfo

    from sumpy.array_context import PyOpenCLArrayContext


def build_grp_interaction(
        actx: PyOpenCLArrayContext, traversal: FMMTraversalInfo,
        classes: TranslationClassesInfo,
) -> dict[int, dict[str, Array]]:
    """
    Build the (tgt half, src parent) interaction data on each level.
    """

    tree = traversal.tree
    level_start_box_nrs = actx.to_numpy(tree.level_start_box_nrs)

    tgt_ids = actx.to_numpy(traversal.target_or_target_parent_boxes)
    tgt_level_starts = actx.to_numpy(
        traversal.level_start_target_or_target_parent_box_nrs)

    # List-2 src box IDs over all levels, sorted by tgt box.
    list2_src_ids = actx.to_numpy(traversal.from_sep_siblings_lists)
    # list2_src_ids[list2_src_starts[i]:list2_src_starts[i+1]]
    # returns the List-2 src box IDs for tgt_ids[i].
    list2_src_starts = actx.to_numpy(traversal.from_sep_siblings_starts)

    # Each List-2 interaction has a translation class ID.
    # Interactions with the same displacement on the same level share an ID.
    # Boxtree numbers the distinct classes consecutively across all levels.
    translation_class_ids = actx.to_numpy(
        classes.from_sep_siblings_translation_classes)

    # translation_class_level_starts[lev+1] - translation_class_level_starts[lev]
    # represents the number of distinct translation classes on level lev.
    translation_class_level_starts = actx.to_numpy(
        classes.from_sep_siblings_translation_classes_level_starts)

    # ===== Find each child box's index within its parent =====

    box_parent_ids = actx.to_numpy(tree.box_parent_ids)
    # box_child_ids has shape (8, tree.nboxes).
    # The i-th row holds each box's i-th child ID. The eight possible children
    # are numbered by 4*x + 2*y + z, with x, y, z in {0, 1}.
    # A zero entry marks a missing child.
    box_child_ids = actx.to_numpy(tree.box_child_ids)[:, :tree.nboxes]
    child_index_in_parent = np.zeros(tree.nboxes, dtype=np.int32)
    for child_index, child_ids in enumerate(box_child_ids):
        child_index_in_parent[child_ids[child_ids != 0]] = child_index

    children = np.array(list(product(range(2), repeat=3)), dtype=np.int32)
    offset_nbr = (children[:4, None] - children[None, :] + 1) @ [3**2, 3, 1]

    levels = {}
    for lev in range(tree.nlevels):
        if translation_class_level_starts[lev] == translation_class_level_starts[lev+1]:
            continue

        # ===== Group tgt boxes into halves and src boxes by parent =====

        # Tgt box IDs on the current level.
        tgt_ids_lev = tgt_ids[tgt_level_starts[lev]:tgt_level_starts[lev+1]]

        # List-2 src box IDs ordered by tgt boxes on the current level.
        list2_src_start = list2_src_starts[tgt_level_starts[lev]]
        list2_src_stop = list2_src_starts[tgt_level_starts[lev+1]]
        list2_src_ids_lev = list2_src_ids[list2_src_start:list2_src_stop]

        # The child index of tgt/src boxes within their parent.
        tgt_child_in_parent = child_index_in_parent[tgt_ids_lev]
        src_child_in_parent = child_index_in_parent[list2_src_ids_lev]

        # ----- Tgt half IDs -----

        # Each half of the tgt parent is numbered by 2*box_parent_id + child_index//4.
        tgt_half_ids_lev = (
            2*box_parent_ids[tgt_ids_lev] + tgt_child_in_parent // 4)
        unique_tgt_half_ids, tgt_half_indices = np.unique(
            tgt_half_ids_lev, return_inverse=True)

        tgt_half_children = np.full(
            (unique_tgt_half_ids.size, 4), -1, dtype=np.int32)
        tgt_half_children[tgt_half_indices, tgt_child_in_parent % 4] = (
            tgt_ids_lev - level_start_box_nrs[lev])

        # ----- Src parents -----

        unique_src_parent_ids, src_parent_indices = np.unique(
            box_parent_ids[list2_src_ids_lev], return_inverse=True)
        src_children = np.full((unique_src_parent_ids.size, 8), -1, dtype=np.int32)
        src_children[src_parent_indices, src_child_in_parent] = (
            list2_src_ids_lev - level_start_box_nrs[lev])

        # ===== Build interaction list for (tgt half, src parent) =====

        # ----- Tgt half and child of each List-2 interaction -----

        # Number of List-2 src boxes of each tgt box on this level.
        nsrc_per_tgt_lev = np.diff(
            list2_src_starts[tgt_level_starts[lev]:tgt_level_starts[lev+1]+1])

        # Tgt box tgt_ids_lev[i] is assigned to tgt_half_indices[i].
        # If it has n List-2 src boxes, repeat its half and child indices n times.
        list2_tgt_half_indices = np.repeat(tgt_half_indices, nsrc_per_tgt_lev)
        list2_tgt_child_in_half = np.repeat(tgt_child_in_parent % 4, nsrc_per_tgt_lev)

        # ----- (Tgt half, src parent) pairs -----

        # The total number of possible (tgt half, src parent)
        # interactions is unique_tgt_half_ids.size * unique_src_parent_ids.size.
        #
        # For each (tgt box, src box), we find its (tgt half, src parent), which is
        # numbered by tgt_half_index*nsrc_parents + src_parent_index.
        tgt_half_src_parent_ids = np.ravel_multi_index(
            (list2_tgt_half_indices, src_parent_indices),
            (unique_tgt_half_ids.size, unique_src_parent_ids.size))

        unique_tgt_half_src_parent_ids, tgt_half_src_parent_indices = np.unique(
            tgt_half_src_parent_ids, return_inverse=True)

        # Each (used_tgt_halves[i], tgt_half_src_parents[i]) is a
        # distinct (tgt half, src parent) List-2 interaction pair.
        used_tgt_halves, tgt_half_src_parents = np.unravel_index(
            unique_tgt_half_src_parent_ids,
            (unique_tgt_half_ids.size, unique_src_parent_ids.size))

        tgt_half_src_parent_starts = np.searchsorted(
            used_tgt_halves, np.arange(unique_tgt_half_ids.size + 1),
        ).astype(np.int32)

        # ----- Masks -----

        # Each (tgt half, src parent) has up to 4 * 8 = 32 (tgt child, src child)
        # pairs. The length of bit_indices is the sum of the List-2 lengths
        # over all tgt boxes on this level.
        bit_indices = 8*list2_tgt_child_in_half + src_child_in_parent

        # Number of distinct (tgt half, src parent) interaction pairs.
        ntgt_half_src_parents = unique_tgt_half_src_parent_ids.size

        # For each (tgt half, src parent), we need to know which of its
        # (tgt child, src child) pairs are List-2 interactions on the given level.
        # To that end, we store them as one uint32: each interaction has a distinct
        # bit index k and gets the value 2**k, and we sum up the values.
        # The sum is equivalent to the bitwise OR below.
        bit_values = 1 << bit_indices.astype(np.uint32)
        masks = np.zeros(ntgt_half_src_parents, dtype=np.uint32)
        np.bitwise_or.at(masks, tgt_half_src_parent_indices, bit_values)

        # For each (tgt half, src parent), we need to know which src children to load.
        src_child_masks = np.zeros(ntgt_half_src_parents, dtype=np.int32)
        np.bitwise_or.at(src_child_masks, tgt_half_src_parent_indices,
                         1 << src_child_in_parent)

        # ===== Determine translation class =====

        # For each (tgt half, src parent), there are at most 4 * 8 = 32 pairs if one
        # counts naively. However, some offsets are duplicated between pairs.
        # The number of distinct offsets is at most 2 * 3 * 3 = 18.

        # Assign offset numbering for each (tgt, src) List-2 interaction.
        list2_offset_nbr = offset_nbr[
            list2_tgt_child_in_half, src_child_in_parent]

        # Each row of offset_classes represents one (tgt half, src parent) pair,
        # and its columns represent the offset numbers. Unused entries are -1.
        offset_classes = np.full((ntgt_half_src_parents, 18), -1, dtype=np.int32)
        list2_classes = (
            translation_class_ids[list2_src_start:list2_src_stop]
            - translation_class_level_starts[lev])
        offset_classes[tgt_half_src_parent_indices, list2_offset_nbr] = list2_classes

        # ===== Upload the per-level arrays =====

        arrays = {
            "tgt_half_children": tgt_half_children,
            "src_children": src_children,
            "tgt_half_src_parent_starts": tgt_half_src_parent_starts,
            "tgt_half_src_parents": tgt_half_src_parents.astype(np.int32),
            "masks": masks,
            "src_child_masks": src_child_masks,
            "offset_classes": offset_classes,
        }
        levels[lev] = {
            name: actx.freeze(actx.from_numpy(values))
            for name, values in arrays.items()
        }
    return levels


@cache
def m2l_grp_kernel(nbins: int) -> lp.TranslationUnit:

    # ===== Init instructions for (itgt_half, ibin) =====

    tgt_child_init = [f"""
        <> acc_{child} = 0.0j {{id=init_{child}}}
        """ for child in range(4)]

    # ===== Load instructions for (itgt_half, isrc_parent, ibin) =====

    # Each src_child_mask has 8 bits, one bit for each src child. For a given
    # (itgt_half, isrc_parent, ibin), we load only the src children whose bit is set.
    src_child_loads = [f"""
        if src_child_mask & {1 << child}
            <> src_{child} = \
                src_expansions[src_children[src_parent, {child}], ibin] \
                {{id=load_{child}}}
        end
        """ for child in range(8)]

    # ===== Update instructions for (itgt_half, isrc_parent, ibin) =====

    # The number of distinct offsets between the children of (tgt half, src parent)
    # is (at most) 18, with numbering defined in offset_nbr.
    children = np.array(list(product(range(2), repeat=3)), dtype=np.int32)
    offset_nbr = (children[:4, None] - children[None, :] + 1) @ [3**2, 3, 1]

    tgt_child_updates = []
    for offset in range(18):
        # Each read waits for the previous offset's updates.
        previous = "init_*:load_*" if offset == 0 else f"update_*_{offset-1}"

        targets, sources = np.where(offset_nbr == offset)
        bits = [1 << (8*int(t) + int(s)) for t, s in zip(targets, sources, strict=True)]
        # Load the M2L translation class data.
        tgt_child_updates.append(f"""
            if mask & {sum(bits)}
                <> translation_classes_data_{offset} = \
                    translation_classes_data[
                        offset_classes[isrc_parent, {offset}], ibin] \
                    {{id=read_{offset}, dep={previous}}}
            """)
        for t, s, bit in zip(targets, sources, bits, strict=True):
            tgt_child_updates.append(f"""
                if mask & {bit}
                    acc_{t} = acc_{t} + src_{s} * translation_classes_data_{offset} \
                        {{id=update_{t}_{offset}, dep=read_{offset}}}
                end
                """)
        tgt_child_updates.append("end")

    # ===== Store instructions for (itgt_half, ibin) =====

    tgt_child_stores = [f"""
        <> tgt_half_child_{child} = tgt_half_children[itgt_half, {child}]
        if tgt_half_child_{child} >= 0
            tgt_expansions[tgt_half_child_{child}, ibin] = acc_{child} \
                {{id=write_{child}, dep=update_{child}_*, nosync=write_*}}
        end
        """ for child in range(4)]

    # ===== Build the kernel and its GPU schedule =====

    program = make_loopy_program(
        [f"{{[itgt_half, ibin]: 0 <= itgt_half < ntgt_halves and 0 <= ibin < {nbins}}}",
         "{[isrc_parent]: isrc_parent_start <= isrc_parent < isrc_parent_stop}"],
        [
            "for itgt_half, ibin",
                *tgt_child_init,
                "<> isrc_parent_start = tgt_half_src_parent_starts[itgt_half]",
                "<> isrc_parent_stop = tgt_half_src_parent_starts[itgt_half+1]",
                "for isrc_parent",
                    "<> src_parent = tgt_half_src_parents[isrc_parent]",
                    "<> src_child_mask = src_child_masks[isrc_parent]",
                    "<> mask = masks[isrc_parent]",
                    *src_child_loads,
                    *tgt_child_updates,
                "end",
                *tgt_child_stores,
            "end",
        ],
        [
            lp.GlobalArg("src_expansions", np.complex128,
                         shape=("nboxes_lev", nbins), offset=lp.auto),
            lp.GlobalArg("tgt_expansions", np.complex128,
                         shape=("nboxes_lev", nbins),
                         offset=lp.auto, is_input=False, is_output=True),
            lp.GlobalArg("translation_classes_data", np.complex128,
                         shape=("nclasses", nbins), offset=lp.auto),
            lp.GlobalArg("tgt_half_children", np.int32, shape=("ntgt_halves", 4)),
            lp.GlobalArg("src_children", np.int32, shape=("nsrc_parents", 8)),
            lp.GlobalArg("tgt_half_src_parent_starts", np.int32,
                         shape=("ntgt_halves+1",)),
            lp.GlobalArg("tgt_half_src_parents,src_child_masks", np.int32,
                         shape=("ntgt_half_src_parents",)),
            lp.GlobalArg("masks", np.uint32,
                         shape=("ntgt_half_src_parents",)),
            lp.GlobalArg("offset_classes", np.int32,
                         shape=("ntgt_half_src_parents", 18)),
            lp.ValueArg("nboxes_lev,nclasses,ntgt_halves,nsrc_parents", np.int32),
            lp.ValueArg("ntgt_half_src_parents", np.int32),
        ],
        name="m2l_grp",
        silenced_warnings=["write_race(write_*)"],
    )
    program = lp.split_iname(program, "ibin", 32, outer_tag="g.1", inner_tag="l.0")
    program = lp.tag_inames(program, {"itgt_half": "g.0"})
    return program
