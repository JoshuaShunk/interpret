// Copyright (c) 2023 The InterpretML Contributors
// Licensed under the MIT license.
// Author: Paul Koch <code@koch.ninja>

#ifdef BRIDGE_METAL_32

#include <cmath>
#include <limits>
#include <type_traits>

#import <Metal/Metal.h>

#include "libebm.h"
#include "logging.h"
#include "unzoned.h"

#define ZONE_metal
#include "zones.h"

#include "bridge.h"
#include "common.hpp"
#include "bridge.hpp"

#include "Registration.hpp"
#include "Objective.hpp"

#include "math.hpp"
#include "approximate_math.hpp"
#include "compute_wrapper.hpp"

namespace DEFINED_ZONE_NAME {
#ifndef DEFINED_ZONE_NAME
#error DEFINED_ZONE_NAME must be defined
#endif // DEFINED_ZONE_NAME

struct Metal_32_Float;
struct Metal_32_Int;

template<bool bNegateInput = false,
      bool bNaNPossible = true,
      bool bUnderflowPossible = true,
      bool bOverflowPossible = true>
inline Metal_32_Float Exp(const Metal_32_Float& val) noexcept;
template<bool bNegateOutput = false,
      bool bNaNPossible = true,
      bool bNegativePossible = true,
      bool bZeroPossible = true,
      bool bPositiveInfinityPossible = true>
inline Metal_32_Float Log(const Metal_32_Float& val) noexcept;

// this is super-special and included inside the zone namespace
#include "objective_registrations.hpp"

struct Metal_32_Int final {
   friend Metal_32_Float;
   friend inline Metal_32_Float IfThenElse(const Metal_32_Int & cmp, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept;
   friend inline Metal_32_Float IfAdd(const Metal_32_Int & cmp, const Metal_32_Float & base, const Metal_32_Float & addend) noexcept;

   using T = uint32_t;
   using TPack = uint32_t;
   static_assert(std::is_unsigned<T>::value, "T must be an unsigned integer type");
   static_assert(std::is_same<UIntBig, T>::value || std::is_same<UIntSmall, T>::value,
      "T must be either UIntBig or UIntSmall");
   static constexpr AccelerationFlags k_zone = AccelerationFlags_NONE;
   static constexpr int k_cSIMDShift = 0;
   static constexpr int k_cSIMDPack = 1 << k_cSIMDShift;
   static constexpr int k_cTypeShift = 2;
   static_assert(1 << k_cTypeShift == sizeof(T), "k_cTypeShift must be equivalent to the type size");

   ATTRIBUTE_WARNING_DISABLE_UNINITIALIZED_MEMBER
   inline Metal_32_Int() noexcept {
   }

   inline Metal_32_Int(const T & val) noexcept : m_data(val) {
   }

   inline static Metal_32_Int Load(const T * const a) noexcept {
      return Metal_32_Int(*a);
   }

   inline void Store(T * const a) const noexcept {
      *a = m_data;
   }

   inline static Metal_32_Int LoadBytes(const uint8_t * const a) noexcept {
      return Metal_32_Int(*a);
   }

   template<typename TFunc, typename... TArgs>
   static inline void Execute(const TFunc & func, const TArgs &... args) noexcept {
      func(0, (args.m_data)...);
   }

   inline static Metal_32_Int MakeIndexes() noexcept {
      return Metal_32_Int(0);
   }

   inline Metal_32_Int operator~() const noexcept {
      return Metal_32_Int(~m_data);
   }

   friend inline Metal_32_Int operator==(const Metal_32_Int & left, const Metal_32_Int & right) noexcept {
      return left.m_data == right.m_data ? Metal_32_Int{static_cast<uint32_t>(int32_t{-1})} : Metal_32_Int{0};
   }

   inline Metal_32_Int operator+ (const Metal_32_Int & other) const noexcept {
      return Metal_32_Int(m_data + other.m_data);
   }

   inline Metal_32_Int operator- (const Metal_32_Int & other) const noexcept {
      return Metal_32_Int(m_data - other.m_data);
   }

   inline Metal_32_Int operator* (const T & other) const noexcept {
      return Metal_32_Int(m_data * other);
   }

   inline Metal_32_Int operator>> (int shift) const noexcept {
      return Metal_32_Int(m_data >> shift);
   }

   inline Metal_32_Int operator<< (int shift) const noexcept {
      return Metal_32_Int(m_data << shift);
   }

   inline Metal_32_Int operator& (const Metal_32_Int & other) const noexcept {
      return Metal_32_Int(m_data & other.m_data);
   }

   inline Metal_32_Int operator| (const Metal_32_Int & other) const noexcept {
      return Metal_32_Int(m_data | other.m_data);
   }

   friend inline Metal_32_Int IfThenElse(const Metal_32_Int & cmp, const Metal_32_Int & trueVal, const Metal_32_Int & falseVal) noexcept {
      return cmp.m_data ? trueVal : falseVal;
   }

   friend inline Metal_32_Int IfAdd(const Metal_32_Int & cmp, const Metal_32_Int & base, const Metal_32_Int & addend) noexcept {
      return cmp.m_data ? base + addend : base;
   }

   friend inline Metal_32_Int PermuteForInterleaf(const Metal_32_Int & val) noexcept {
      return val;
   }

private:
   TPack m_data;
};
static_assert(std::is_standard_layout<Metal_32_Int>::value && std::is_trivially_copyable<Metal_32_Int>::value,
   "This allows offsetof, memcpy, memset, inter-language, GPU and cross-machine use where needed");


struct Metal_32_Float final {
   using T = float;
   using TPack = float;
   using TInt = Metal_32_Int;
   static_assert(std::is_same<FloatBig, T>::value || std::is_same<FloatSmall, T>::value,
      "T must be either FloatBig or FloatSmall");
   static constexpr AccelerationFlags k_zone = TInt::k_zone;
   static constexpr int k_cSIMDShift = TInt::k_cSIMDShift;
   static constexpr int k_cSIMDPack = TInt::k_cSIMDPack;
   static constexpr int k_cTypeShift = TInt::k_cTypeShift;
   static_assert(1 << k_cTypeShift == sizeof(T), "k_cTypeShift must be equivalent to the type size");

   ATTRIBUTE_WARNING_DISABLE_UNINITIALIZED_MEMBER
   inline Metal_32_Float() noexcept {
   }

   inline Metal_32_Float(const double val) noexcept : m_data(static_cast<T>(val)) {
   }
   inline Metal_32_Float(const float val) noexcept : m_data(static_cast<T>(val)) {
   }
   inline Metal_32_Float(const int val) noexcept : m_data(static_cast<T>(val)) {
   }
   explicit inline Metal_32_Float(const Metal_32_Int & val) noexcept : m_data(static_cast<T>(val.m_data)) {
   }


   inline Metal_32_Float operator+() const noexcept {
      return *this;
   }

   inline Metal_32_Float operator-() const noexcept {
      return Metal_32_Float(-m_data);
   }


   inline Metal_32_Float operator+ (const Metal_32_Float & other) const noexcept {
      return Metal_32_Float(m_data + other.m_data);
   }

   inline Metal_32_Float operator- (const Metal_32_Float & other) const noexcept {
      return Metal_32_Float(m_data - other.m_data);
   }

   inline Metal_32_Float operator* (const Metal_32_Float & other) const noexcept {
      return Metal_32_Float(m_data * other.m_data);
   }

   inline Metal_32_Float operator/ (const Metal_32_Float & other) const noexcept {
      return Metal_32_Float(m_data / other.m_data);
   }


   inline Metal_32_Float & operator+= (const Metal_32_Float & other) noexcept {
      *this = (*this) + other;
      return *this;
   }

   inline Metal_32_Float & operator-= (const Metal_32_Float & other) noexcept {
      *this = (*this) - other;
      return *this;
   }

   inline Metal_32_Float & operator*= (const Metal_32_Float & other) noexcept {
      *this = (*this) * other;
      return *this;
   }

   inline Metal_32_Float & operator/= (const Metal_32_Float & other) noexcept {
      *this = (*this) / other;
      return *this;
   }


   friend inline Metal_32_Float operator+ (const double val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) + other;
   }

   friend inline Metal_32_Float operator- (const double val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) - other;
   }

   friend inline Metal_32_Float operator* (const double val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) * other;
   }

   friend inline Metal_32_Float operator/ (const double val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) / other;
   }


   friend inline Metal_32_Float operator+ (const float val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) + other;
   }

   friend inline Metal_32_Float operator- (const float val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) - other;
   }

   friend inline Metal_32_Float operator* (const float val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) * other;
   }

   friend inline Metal_32_Float operator/ (const float val, const Metal_32_Float & other) noexcept {
      return Metal_32_Float(val) / other;
   }


   friend inline Metal_32_Int operator== (const Metal_32_Float & left, const Metal_32_Float & right) noexcept {
      return left.m_data == right.m_data ? Metal_32_Int{static_cast<uint32_t>(int32_t{-1})} : Metal_32_Int{0};
   }

   friend inline Metal_32_Int operator< (const Metal_32_Float & left, const Metal_32_Float & right) noexcept {
      return left.m_data < right.m_data ? Metal_32_Int{static_cast<uint32_t>(int32_t{-1})} : Metal_32_Int{0};
   }

   friend inline Metal_32_Int operator<= (const Metal_32_Float & left, const Metal_32_Float & right) noexcept {
      return left.m_data <= right.m_data ? Metal_32_Int{static_cast<uint32_t>(int32_t{-1})} : Metal_32_Int{0};
   }


   inline static Metal_32_Float Load(const T * const a) noexcept {
      return Metal_32_Float(*a);
   }

   inline void Store(T * const a) const noexcept {
      *a = m_data;
   }

   template<int cShift = k_cTypeShift>
   inline static Metal_32_Float Load(const T * const a, const TInt & i) noexcept {
      return Metal_32_Float(*IndexByte(a, static_cast<size_t>(i.m_data) << cShift));
   }

   template<int cShift = k_cTypeShift>
   inline void Store(T * const a, const TInt & i) const noexcept {
      *IndexByte(a, static_cast<size_t>(i.m_data) << cShift) = m_data;
   }

   template<int cShift>
   inline static void DoubleLoad(const T * const a, const Metal_32_Int & i, Metal_32_Float & ret1, Metal_32_Float & ret2) noexcept {
      const uint64_t * const p = reinterpret_cast<const uint64_t *>(a);
      const uint64_t val = *IndexByte(p, static_cast<size_t>(i.m_data) << cShift);
      float aFloats[2];
      memcpy(aFloats, &val, sizeof(val));
      ret1 = Metal_32_Float(aFloats[0]);
      ret2 = Metal_32_Float(aFloats[1]);
   }

   template<int cShift>
   inline static void DoubleStore(T * const a, const TInt & i, const Metal_32_Float & val1, const Metal_32_Float & val2) noexcept {
      float aFloats[2];
      aFloats[0] = val1.m_data;
      aFloats[1] = val2.m_data;
      uint64_t packed;
      memcpy(&packed, aFloats, sizeof(packed));
      *IndexByte(reinterpret_cast<uint64_t *>(a), static_cast<size_t>(i.m_data) << cShift) = packed;
   }

   inline static void Interleaf(const Metal_32_Float & val0, const Metal_32_Float & val1, Metal_32_Float & ret0, Metal_32_Float & ret1) noexcept {
      ret0 = val0;
      ret1 = val1;
   }

   template<typename TFunc>
   friend inline Metal_32_Float ApplyFunc(const TFunc & func, const Metal_32_Float & val) noexcept {
      return Metal_32_Float(func(val.m_data));
   }

   template<typename TFunc, typename... TArgs>
   static inline void Execute(const TFunc & func, const TArgs &... args) noexcept {
      func(0, (args.m_data)...);
   }

   friend inline Metal_32_Float IfThenElse(const Metal_32_Int & cmp, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept {
      return cmp.m_data ? trueVal : falseVal;
   }

   friend inline Metal_32_Float IfAdd(const Metal_32_Int & cmp, const Metal_32_Float & base, const Metal_32_Float & addend) noexcept {
      return cmp.m_data ? base + addend : base;
   }

   friend inline Metal_32_Float IfLess(const Metal_32_Float & cmp1, const Metal_32_Float & cmp2, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept {
      return cmp1.m_data < cmp2.m_data ? trueVal : falseVal;
   }

   friend inline Metal_32_Float IfEqual(const Metal_32_Float & cmp1, const Metal_32_Float & cmp2, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept {
      return cmp1.m_data == cmp2.m_data ? trueVal : falseVal;
   }

   friend inline Metal_32_Float IfNaN(const Metal_32_Float & cmp, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept {
      return std::isnan(cmp.m_data) ? trueVal : falseVal;
   }

   friend inline Metal_32_Float IfEqual(const Metal_32_Int & cmp1, const Metal_32_Int & cmp2, const Metal_32_Float & trueVal, const Metal_32_Float & falseVal) noexcept {
      return cmp1.m_data == cmp2.m_data ? trueVal : falseVal;
   }

   friend inline Metal_32_Int IsNaN(const Metal_32_Float & cmp) noexcept {
      return std::isnan(cmp.m_data) ? Metal_32_Int{static_cast<uint32_t>(int32_t{-1})} : Metal_32_Int{0};
   }

   static inline Metal_32_Int ReinterpretInt(const Metal_32_Float & val) noexcept {
      Metal_32_Int::T mem;
      memcpy(&mem, &val.m_data, sizeof(T));
      return Metal_32_Int(mem);
   }

   static inline Metal_32_Float ReinterpretFloat(const Metal_32_Int & val) noexcept {
      T mem;
      memcpy(&mem, &val.m_data, sizeof(T));
      return Metal_32_Float(mem);
   }

   friend inline Metal_32_Float Round(const Metal_32_Float & val) noexcept {
      return Metal_32_Float(std::round(val.m_data));
   }

   friend inline Metal_32_Float Abs(const Metal_32_Float & val) noexcept {
      return Metal_32_Float(std::abs(val.m_data));
   }

   friend inline Metal_32_Float FastApproxReciprocal(const Metal_32_Float & val) noexcept {
      return Metal_32_Float(T { 1.0 } / val.m_data);
   }

   friend inline Metal_32_Float FastApproxDivide(const Metal_32_Float & dividend, const Metal_32_Float & divisor) noexcept {
      return Metal_32_Float(dividend.m_data / divisor.m_data);
   }

   friend inline Metal_32_Float FusedMultiplyAdd(const Metal_32_Float & mul1, const Metal_32_Float & mul2, const Metal_32_Float & add) noexcept {
      return mul1 * mul2 + add;
   }

   friend inline Metal_32_Float FusedNegateMultiplyAdd(const Metal_32_Float & mul1, const Metal_32_Float & mul2, const Metal_32_Float & add) noexcept {
      return add - mul1 * mul2;
   }

   friend inline Metal_32_Float FusedMultiplySubtract(const Metal_32_Float & mul1, const Metal_32_Float & mul2, const Metal_32_Float & subtract) noexcept {
      return mul1 * mul2 - subtract;
   }

   friend inline Metal_32_Float Sqrt(const Metal_32_Float & val) noexcept {
      return Metal_32_Float(std::sqrt(val.m_data));
   }

   template<bool bUseApprox,
         bool bNegateInput = false,
         bool bNaNPossible = true,
         bool bUnderflowPossible = true,
         bool bOverflowPossible = true,
         bool bSpecialCaseZero = false,
         typename std::enable_if<!bUseApprox, int>::type = 0>
   static inline Metal_32_Float ApproxExp(
         const Metal_32_Float & val,
         const int32_t addExpSchraudolphTerm = k_expTermZeroMeanErrorForSoftmaxWithZeroedLogit) noexcept {
      UNUSED(addExpSchraudolphTerm);
      return Exp<bNegateInput, bNaNPossible, bUnderflowPossible, bOverflowPossible>(val);
   }

   template<bool bUseApprox,
         bool bNegateInput = false,
         bool bNaNPossible = true,
         bool bUnderflowPossible = true,
         bool bOverflowPossible = true,
         bool bSpecialCaseZero = false,
         typename std::enable_if<bUseApprox, int>::type = 0>
   static inline Metal_32_Float ApproxExp(
         const Metal_32_Float & val,
         const int32_t addExpSchraudolphTerm = k_expTermZeroMeanErrorForSoftmaxWithZeroedLogit) noexcept {
      return Metal_32_Float(ExpApproxSchraudolph<
         bNegateInput, bNaNPossible, bUnderflowPossible, bOverflowPossible, bSpecialCaseZero
      >(val.m_data, addExpSchraudolphTerm));
   }

   template<bool bUseApprox,
         bool bNegateOutput = false,
         bool bNaNPossible = true,
         bool bNegativePossible = false,
         bool bZeroPossible = false,
         bool bPositiveInfinityPossible = false,
         typename std::enable_if<!bUseApprox, int>::type = 0>
   static inline Metal_32_Float ApproxLog(
         const Metal_32_Float & val,
         const float addLogSchraudolphTerm = k_logTermLowerBoundInputCloseToOne) noexcept {
      UNUSED(addLogSchraudolphTerm);
      return Log<bNegateOutput, bNaNPossible, bNegativePossible, bZeroPossible, bPositiveInfinityPossible>(val);
   }

   template<bool bUseApprox,
         bool bNegateOutput = false,
         bool bNaNPossible = true,
         bool bNegativePossible = false,
         bool bZeroPossible = false,
         bool bPositiveInfinityPossible = false,
         typename std::enable_if<bUseApprox, int>::type = 0>
   static inline Metal_32_Float ApproxLog(
         const Metal_32_Float & val,
         const float addLogSchraudolphTerm = k_logTermLowerBoundInputCloseToOne) noexcept {
      return Metal_32_Float(LogApproxSchraudolph<
         bNegateOutput, bNaNPossible, bNegativePossible, bZeroPossible, bPositiveInfinityPossible
      >(val.m_data, addLogSchraudolphTerm));
   }

   friend inline T Sum(const Metal_32_Float & val) noexcept {
      return val.m_data;
   }


   template<typename TObjective,
         bool bCollapsed,
         bool bValidation,
         bool bWeight,
         bool bHessian,
         bool bUseApprox,
         size_t cCompilerScores>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorApplyUpdate(const Objective * const pObjective, ApplyUpdateBridge * const pData) noexcept {
      RemoteApplyUpdate<TObjective, bCollapsed, bValidation, bWeight, bHessian, bUseApprox, cCompilerScores>(pObjective, pData);
      return Error_None;
   }

   template<bool bHessian, bool bWeight, bool bCollapsed, size_t cCompilerScores, bool bParallel>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorBinSumsBoosting(BinSumsBoostingBridge * const pParams) noexcept {
      RemoteBinSumsBoosting<Metal_32_Float, bHessian, bWeight, bCollapsed, cCompilerScores, bParallel>(pParams);
      return Error_None;
   }

   template<bool bHessian, bool bWeight, size_t cCompilerScores, size_t cCompilerDimensions>
   INLINE_RELEASE_TEMPLATED static ErrorEbm OperatorBinSumsInteraction(BinSumsInteractionBridge * const pParams) noexcept {
      RemoteBinSumsInteraction<Metal_32_Float, bHessian, bWeight, cCompilerScores, cCompilerDimensions>(pParams);
      return Error_None;
   }


private:

   TPack m_data;
};
static_assert(std::is_standard_layout<Metal_32_Float>::value && std::is_trivially_copyable<Metal_32_Float>::value,
   "This allows offsetof, memcpy, memset, inter-language, GPU and cross-machine use where needed");

template<bool bNegateInput, bool bNaNPossible, bool bUnderflowPossible, bool bOverflowPossible>
inline Metal_32_Float Exp(const Metal_32_Float& val) noexcept {
   return Exp32<Metal_32_Float, bNegateInput, bNaNPossible, bUnderflowPossible, bOverflowPossible>(val);
}

template<bool bNegateOutput,
      bool bNaNPossible,
      bool bNegativePossible,
      bool bZeroPossible,
      bool bPositiveInfinityPossible>
inline Metal_32_Float Log(const Metal_32_Float& val) noexcept {
   return Log32<Metal_32_Float,
         bNegateOutput,
         bNaNPossible,
         bNegativePossible,
         bZeroPossible,
         bPositiveInfinityPossible>(val);
}


INTERNAL_IMPORT_EXPORT_BODY ErrorEbm ApplyUpdate_Metal_32(
      const ObjectiveWrapper * const pObjectiveWrapper, ApplyUpdateBridge * const pData) {
   const Objective * const pObjective = static_cast<const Objective *>(pObjectiveWrapper->m_pObjective);
   const APPLY_UPDATE_CPP pApplyUpdateCpp =
         (static_cast<FunctionPointersCpp *>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pApplyUpdateCpp;

   return (*pApplyUpdateCpp)(pObjective, pData);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm BinSumsBoosting_Metal_32(
      const ObjectiveWrapper * const pObjectiveWrapper, BinSumsBoostingBridge * const pParams) {
   const BIN_SUMS_BOOSTING_CPP pBinSumsBoostingCpp =
         (static_cast<FunctionPointersCpp *>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pBinSumsBoostingCpp;

   return (*pBinSumsBoostingCpp)(pParams);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm BinSumsInteraction_Metal_32(
      const ObjectiveWrapper * const pObjectiveWrapper, BinSumsInteractionBridge * const pParams) {
   const BIN_SUMS_INTERACTION_CPP pBinSumsInteractionCpp =
         (static_cast<FunctionPointersCpp *>(pObjectiveWrapper->m_pFunctionPointersCpp))->m_pBinSumsInteractionCpp;

   return (*pBinSumsInteractionCpp)(pParams);
}

INTERNAL_IMPORT_EXPORT_BODY ErrorEbm CreateObjective_Metal_32(
   const Config * const pConfig,
   const char * const sObjective,
   const char * const sObjectiveEnd,
   ObjectiveWrapper * const pObjectiveWrapperOut
) {
   pObjectiveWrapperOut->m_pApplyUpdateC = ApplyUpdate_Metal_32;
   pObjectiveWrapperOut->m_pBinSumsBoostingC = BinSumsBoosting_Metal_32;
   pObjectiveWrapperOut->m_pBinSumsInteractionC = BinSumsInteraction_Metal_32;
   ErrorEbm error = ComputeWrapper<Metal_32_Float>::FillWrapper(pObjectiveWrapperOut);
   if(Error_None != error) {
      return error;
   }
   return Objective::CreateObjective<Metal_32_Float>(pConfig, sObjective, sObjectiveEnd, pObjectiveWrapperOut);
}

} // DEFINED_ZONE_NAME

INTERNAL_IMPORT_EXPORT_BODY BoolEbm IsMetalAvailable() {
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      return nil != device ? EBM_TRUE : EBM_FALSE;
   }
}

#endif // BRIDGE_METAL_32
