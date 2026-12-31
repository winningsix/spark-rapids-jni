/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.Scalar;
import org.junit.jupiter.api.Test;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class DictionaryStringsTest {

  @Test
  void testDictionaryScalarPredicatesWithoutExpansion() {
    try (ColumnVector flat = ColumnVector.fromStrings(
             "unused_prefix", "alpha_one", null, "beta_two", "alpha_one", "gamma_one");
         DictionaryStrings.DictionaryColumn dict = DictionaryStrings.encode(flat);
         DictionaryStrings.DictionaryColumn sliced = dict.subVector(1, 6);
         Scalar prefix = Scalar.fromString("alpha");
         Scalar suffix = Scalar.fromString("_one");
         Scalar substr = Scalar.fromString("ta_t");
         ColumnVector starts = DictionaryStrings.startsWith(sliced, prefix);
         ColumnVector ends = DictionaryStrings.endsWith(sliced, suffix);
         ColumnVector has = DictionaryStrings.contains(sliced, substr);
         ColumnVector expStarts = ColumnVector.fromBoxedBooleans(true, null, false, true, false);
         ColumnVector expEnds = ColumnVector.fromBoxedBooleans(true, null, false, true, true);
         ColumnVector expHas = ColumnVector.fromBoxedBooleans(false, null, true, false, false)) {
      assertColumnsAreEqual(expStarts, starts);
      assertColumnsAreEqual(expEnds, ends);
      assertColumnsAreEqual(expHas, has);
    }
  }

  @Test
  void testBorrowedKeysAndIndicesPredicates() {
    try (ColumnVector keys = ColumnVector.fromStrings("alpha_one", "beta_two", "gamma_one");
         ColumnVector rawIndices = ColumnVector.fromBoxedInts(2, 0, null, 1, 0, 2);
         ColumnView slicedIndices = rawIndices.subVector(1, 6);
         Scalar prefix = Scalar.fromString("alpha");
         Scalar suffix = Scalar.fromString("_one");
         ColumnVector starts = DictionaryStrings.startsWith(keys, slicedIndices, prefix);
         ColumnVector ends = DictionaryStrings.endsWith(keys, slicedIndices, suffix);
         ColumnVector expStarts = ColumnVector.fromBoxedBooleans(true, null, false, true, false);
         ColumnVector expEnds = ColumnVector.fromBoxedBooleans(true, null, false, true, true)) {
      assertColumnsAreEqual(expStarts, starts);
      assertColumnsAreEqual(expEnds, ends);
    }
  }

  @Test
  void testDictionaryTransformsRetainAndDecodeSafelyAfterInputClose() {
    DictionaryStrings.DictionaryColumn upperRetained;
    DictionaryStrings.DictionaryColumn lowerDecoded;
    DictionaryStrings.DictionaryColumn trimmedRetained;
    try (ColumnVector flat = ColumnVector.fromStrings(
             " drop ", " Alpha ", null, " BETA ", " Alpha ", " BETA ");
         DictionaryStrings.DictionaryColumn dict = DictionaryStrings.encode(flat);
         DictionaryStrings.DictionaryColumn sliced = dict.subVector(1, 6)) {
      upperRetained = DictionaryStrings.toUpper(sliced, 16);
      lowerDecoded = DictionaryStrings.toLower(sliced, 1);
      trimmedRetained = DictionaryStrings.trim(sliced, 16);
    }
    // Input dictionary and slice are now closed; verify returned DictionaryColumns own all memory.
    try (DictionaryStrings.DictionaryColumn u = upperRetained;
         DictionaryStrings.DictionaryColumn l = lowerDecoded;
         DictionaryStrings.DictionaryColumn t = trimmedRetained;
         ColumnVector uDecoded = u.decode();
         ColumnVector lCol = l.decode();
         ColumnVector tDecoded = t.decode();
         ColumnVector expUpper = ColumnVector.fromStrings(" ALPHA ", null, " BETA ", " ALPHA ", " BETA ");
         ColumnVector expLower = ColumnVector.fromStrings(" alpha ", null, " beta ", " alpha ", " beta ");
         ColumnVector expTrim = ColumnVector.fromStrings("Alpha", null, "BETA", "Alpha", "BETA")) {
      assertTrue(u.isDictionaryEncoded());
      assertEquals(5, u.getRowCount());
      assertFalse(l.isDictionaryEncoded());
      assertTrue(t.isDictionaryEncoded());
      assertColumnsAreEqual(expUpper, uDecoded);
      assertColumnsAreEqual(expLower, lCol);
      assertColumnsAreEqual(expTrim, tDecoded);
    }
  }
}
